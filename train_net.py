import os
import itertools
import uuid
import weakref
import distutils.version  # compatibility for torch 1.10 tensorboard import
from typing import Any, Dict, List, Set
import logging
from collections import OrderedDict

import torch
from fvcore.nn.precise_bn import get_bn_modules

import detectron2.utils.comm as comm
from detectron2.utils.logger import setup_logger
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import build_detection_train_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch, create_ddp_model, \
    AMPTrainer, SimpleTrainer, hooks
from detectron2.evaluation import COCOEvaluator, LVISEvaluator, verify_results
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.modeling import build_model

from core import DatasetMapper, add_config
from core.util.model_ema import add_model_ema_configs, may_build_model_ema, may_get_ema_checkpointer, EMAHook, \
    apply_model_ema_and_restore, EMADetectionCheckpointer
from core.pascal_voc import register_pascal_voc
from core.pascal_voc_evaluation import PascalVOCDetectionEvaluator


class Register:
    def __init__(self, dataset_root, split, cfg):
        self.dataset_root = dataset_root
        self.super_split = split.split('/')[0]
        self.cfg = cfg

        self.PREDEFINED_SPLITS_DATASET = {
            "my_train": split,
            "my_val": os.path.join(self.super_split, 'test')
        }

    def register_dataset(self):
        """
        purpose: register all splits of datasets with PREDEFINED_SPLITS_DATASET
        """
        for name, split in self.PREDEFINED_SPLITS_DATASET.items():
            register_pascal_voc(name, self.dataset_root, self.super_split, split, self.cfg)


class Trainer(DefaultTrainer):
    """ Extension of the Trainer class adapted """

    def __init__(self, cfg):
        """
        Args:
            cfg (CfgNode):
        """
        super(DefaultTrainer, self).__init__()  # call grandfather's `__init__` while avoid father's `__init()`
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(
            model,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)

        # EMA
        kwargs = {
            'trainer': weakref.proxy(self),
        }
        kwargs.update(may_get_ema_checkpointer(cfg, model))
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg.OUTPUT_DIR,
            **kwargs
            # trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.register_hooks(self.build_hooks())

    def resume_or_load(self, resume: bool = True):
        """
        Extend DefaultTrainer.resume_or_load to print a short, explicit summary about
        Detectron2 bottom_up (ResNet) weights being loaded.
        """        """
        If `resume==True` and `cfg.OUTPUT_DIR` contains the last checkpoint (defined by
        a `last_checkpoint` file), resume from the file. Resuming means loading all
        available states (eg. optimizer and scheduler) and update iteration counter
        from the checkpoint. ``cfg.MODEL.WEIGHTS`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `cfg.MODEL.WEIGHTS` (but will not load other states) and start
        from iteration 0.

        Args:
            resume (bool): whether to do resume or not
        """

        ckpt = self.checkpointer.resume_or_load(self.cfg.MODEL.WEIGHTS, resume=resume)
        if resume and self.checkpointer.has_checkpoint():
                self.start_iter = self.iter + 1
        try:
            if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
                sd = ckpt["model"]
                d2_prefix = "backbone.bottom_up."
                d2_keys = [k for k in sd.keys() if k.startswith(d2_prefix)]
                msg = (
                    f"[WEIGHTS CHECK] checkpoint has {len(d2_keys)} keys under '{d2_prefix}' "
                    f"(Detectron2 ResNet bottom_up)"
                )
                # Use print() to guarantee visibility in terminal logs.
                print(msg, flush=True)
                if len(d2_keys) > 0:
                    show = sorted(d2_keys)[:10]
                    print("[WEIGHTS CHECK] sample keys:\n  " + "\n  ".join(show), flush=True)

            # The checkpoint stores the training iteration that just finished, thus we start
            # at the next iteration
        except Exception:
            pass
        return ckpt

    @classmethod
    def build_model(cls, cfg):
        """
        Returns:
            torch.nn.Module:

        It now calls :func:`detectron2.modeling.build_model`.
        Overwrite it if you'd like a different model.
        """
        model = build_model(cfg)
        logger = logging.getLogger(__name__)
        logger.info("Model:\n{}".format(model))
        # setup EMA
        may_build_model_ema(cfg, model)
        return model

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each builtin dataset.
        For your own dataset, you can simply create an evaluator manually in your
        script and do not have to worry about the hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        if 'lvis' in dataset_name:
            return LVISEvaluator(dataset_name, cfg, True, output_folder)
        else:
            return PascalVOCDetectionEvaluator(dataset_name, cfg)

    @classmethod
    def build_train_loader(cls, cfg):
        mapper = DatasetMapper(cfg, is_train=True)
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_optimizer(cls, cfg, model):
        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for key, value in model.named_parameters(recurse=True):
            if not value.requires_grad:
                continue
            # Avoid duplicating parameters
            if value in memo:
                continue
            memo.add(value)
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY
            if "backbone" in key:
                lr = lr * cfg.SOLVER.BACKBONE_MULTIPLIER
            params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

        def maybe_add_full_model_gradient_clipping(optim):  # optim: the optimizer class
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                    cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                    and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                    and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def ema_test(cls, cfg, model, evaluators=None):
        # model with ema weights
        logger = logging.getLogger("detectron2.trainer")
        if cfg.MODEL_EMA.ENABLED:
            logger.info("Run evaluation with EMA.")
            with apply_model_ema_and_restore(model):
                results = cls.test(cfg, model, evaluators=evaluators)
        else:
            results = cls.test(cfg, model, evaluators=evaluators)
        return results

    def build_hooks(self):
        """
        Build a list of default hooks, including timing, evaluation,
        checkpointing, lr scheduling, precise BN, writing events.

        Returns:
            list[HookBase]:
        """
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0  # save some memory and time for PreciseBN

        ret = [
            hooks.IterationTimer(),
            EMAHook(self.cfg, self.model) if cfg.MODEL_EMA.ENABLED else None,  # EMA hook
            hooks.LRScheduler(),
            hooks.PreciseBN(
                # Run at the same freq as (but before) evaluation.
                cfg.TEST.EVAL_PERIOD,
                self.model,
                # Build a new data loader to not affect training
                self.build_train_loader(cfg),
                cfg.TEST.PRECISE_BN.NUM_ITER,
            )
            if cfg.TEST.PRECISE_BN.ENABLED and get_bn_modules(self.model)
            else None,
        ]

        # Do PreciseBN before checkpointer, because it updates the model and need to
        # be saved by checkpointer.
        # This is not always the best: if checkpointing has a different frequency,
        # some checkpoints may have more precise statistics than others.
        if comm.is_main_process():
            ret.append(hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD))

        def test_and_save_results():
            self._last_eval_results = self.test(self.cfg, self.model)
            return self._last_eval_results

        # Do evaluation after checkpointer, because then if it fails,
        # we can use the saved checkpoint to debug.
        ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD, test_and_save_results))

        if comm.is_main_process():
            # Here the default print/log frequency of each writer is used.
            # run writers in the end, so that evaluation metrics are written
            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret


# Keys defined as float in add_config but often passed as integers on the CLI (e.g. 0, 1).
# YACS merge_from_list parses bare "0" as int, which then fails against float defaults.
_FLOAT_OPT_KEYS = frozenset({"MODEL.OBJ_THRESH", "MODEL.LOSS_KNOWN_IOUS"})


def _coerce_float_cli_opts(opts):
    if not opts:
        return opts
    out = list(opts)
    for i in range(0, len(out) - 1, 2):
        if out[i] not in _FLOAT_OPT_KEYS:
            continue
        raw = out[i + 1]
        if isinstance(raw, bool):
            continue
        try:
            out[i + 1] = str(float(raw))
        except (TypeError, ValueError):
            pass
    return out


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    add_config(cfg)
    add_model_ema_configs(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(_coerce_float_cli_opts(args.opts or []))
    # Keep track of the yaml path inside the config for downstream logic (e.g. continual-learning flags).
    cfg.CONFIG_FILE = args.config_file
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)
    data_register = Register('./datasets/', args.task, cfg)
    data_register.register_dataset()
    if args.eval_only:
        model = Trainer.build_model(cfg)
        kwargs = may_get_ema_checkpointer(cfg, model)
        if cfg.MODEL_EMA.ENABLED:
            ckpt = EMADetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR, **kwargs).resume_or_load(
                cfg.MODEL.WEIGHTS, resume=args.resume
            )
        else:
            ckpt = DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR, **kwargs).resume_or_load(
                cfg.MODEL.WEIGHTS, resume=args.resume
            )
        try:
            if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
                sd = ckpt["model"]
                d2_prefix = "backbone.bottom_up."
                d2_keys = [k for k in sd.keys() if k.startswith(d2_prefix)]
                msg = (
                    f"[WEIGHTS CHECK] checkpoint has {len(d2_keys)} keys under '{d2_prefix}' "
                    f"(Detectron2 ResNet bottom_up)"
                )
                print(msg, flush=True)
                if len(d2_keys) > 0:
                    show = sorted(d2_keys)[:10]
                    print("[WEIGHTS CHECK] sample keys:\n  " + "\n  ".join(show), flush=True)
        except Exception:
            pass
        res = Trainer.ema_test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


def _dist_url_for_launch(args):
    """
    Single-machine TCP rendezvous can trigger Gloo address errors on some stacks
    (e.g. sizeof(impl_) == bytes.size(), 136 vs 45). File init avoids that path.
    """
    if args.num_machines != 1 or args.num_gpus <= 1:
        return args.dist_url
    url = args.dist_url or ""
    if url.startswith("file://"):
        return url
    if url == "auto" or url.startswith("tcp://"):
        # Gloo-only: loopback is a safe default for store/helper paths on one host.
        # Do NOT set NCCL_SOCKET_IFNAME=lo here — NCCL often needs a real NIC; binding
        # to lo causes ncclSystemError (socket failed) at barrier on many Docker/Linux setups.
        if not os.environ.get("GLOO_SOCKET_IFNAME"):
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        pg_path = os.path.join("/tmp", f"d2_dist_pg_{os.getpid()}_{uuid.uuid4().hex}")
        try:
            os.remove(pg_path)
        except FileNotFoundError:
            pass
        file_url = f"file://{pg_path}"
        print(f"[dist] Using file init for single-node multi-GPU (was {url!r}): {file_url}", flush=True)
        return file_url
    return args.dist_url


def _apply_single_host_nccl_defaults(args):
    """
    NCCL often hits ncclSystemError at the first barrier when /dev/shm is small (default Docker 64MB).
    P2P can also fail inside some containers. Both can be overridden via the environment.
    """
    if args.num_machines != 1 or args.num_gpus <= 1:
        return
    if "NCCL_SHM_DISABLE" not in os.environ:
        os.environ["NCCL_SHM_DISABLE"] = "1"
        print("[dist] Set NCCL_SHM_DISABLE=1 (unset or set NCCL_SHM_DISABLE=0 in the shell to opt out)", flush=True)
    in_docker = os.path.exists("/.dockerenv")
    if in_docker and "NCCL_P2P_DISABLE" not in os.environ:
        os.environ["NCCL_P2P_DISABLE"] = "1"
        print("[dist] Docker: set NCCL_P2P_DISABLE=1 (export NCCL_P2P_DISABLE=0 to force-enable P2P)", flush=True)


if __name__ == "__main__":
    parser0 = default_argument_parser()
    parser0.add_argument("--task", default="")
    args = parser0.parse_args()
    print("Command Line Args:", args)
    _apply_single_host_nccl_defaults(args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=_dist_url_for_launch(args),
        args=(args,),
    )
