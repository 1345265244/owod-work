def add_config(cfg):
    # Track the yaml used to build this cfg (helpful for logging/branching logic).
    # It will be overwritten in train_net.setup() when running from a config file.
    cfg.CONFIG_FILE = ""
    cfg.MODEL.NUM_CLASSES = 81
    cfg.MODEL.NUM_PROPOSALS = 300

    # RCNN Head.
    cfg.MODEL.NHEADS = 8
    cfg.MODEL.DROPOUT = 0.0
    cfg.MODEL.DIM_FEEDFORWARD = 2048
    cfg.MODEL.ACTIVATION = 'relu'
    cfg.MODEL.HIDDEN_DIM = 256
    cfg.MODEL.NUM_CLS = 1
    cfg.MODEL.NUM_REG = 3
    cfg.MODEL.NUM_HEADS = 6

    # Dynamic Conv.
    cfg.MODEL.NUM_DYNAMIC = 2
    cfg.MODEL.DIM_DYNAMIC = 64

    # Loss.
    cfg.MODEL.CLASS_WEIGHT = 2.0
    cfg.MODEL.NC = True
    cfg.MODEL.NC_WEIGHT = 0.1
    cfg.MODEL.GIOU_WEIGHT = 2.0
    cfg.MODEL.L1_WEIGHT = 5.0
    cfg.MODEL.DEEP_SUPERVISION = True
    cfg.MODEL.NO_OBJECT_WEIGHT = 0.1
    # Known-objects IoU exponent for loss (matches MODEL.LOSS_KNOWN_IOUS in yaml)
    cfg.MODEL.LOSS_KNOWN_IOUS = 1.0

    # Focal Loss.
    cfg.MODEL.ALPHA = 0.25
    cfg.MODEL.GAMMA = 2.0
    cfg.MODEL.PRIOR_PROB = 0.01

    # Dynamic K
    cfg.MODEL.OTA_K = 5
    cfg.MODEL.FORWARD_K = 1  # O2O / SGROD: max preds per SAM when USE_SAM_SIMOTA=False
    # Unknown matching: True=SAM SimOTA; False=SGROD (IoU threshold + forward_k)
    cfg.MODEL.USE_SAM_SIMOTA = True

    # WARM_UP
    cfg.MODEL.CHANGE_START = 0

    # Diffusion
    cfg.MODEL.SNR_SCALE = 2.0
    cfg.MODEL.SAMPLE_STEP = 1

    # Inference
    cfg.MODEL.USE_NMS = True
    cfg.MODEL.M_STEP = 20
    cfg.MODEL.SAMPLING_METHOD = 'Random_'

    # Disentanglement
    cfg.MODEL.DISENTANGLED = 2  # 0: RandBox, 1: separate head, 2: feature orthogonality
    cfg.MODEL.DECORR_WEIGHT = 1.  # weight for prediction decorrelation loss
    
    # Unknown score threshold for filtering unknown predictions
    cfg.MODEL.OBJ_THRESH = 0.2  # threshold for filtering unknown predictions based on IoU and objectness score
    cfg.MODEL.SAM_IOU_THRESHOLD = 0.5  # IoU threshold for matching predictions with SAM boxes
    cfg.MODEL.SAM_PRIOR_NUM = 200  # max number of SAM prior boxes used per image
    # IoU threshold to filter SAM boxes that heavily overlap GT boxes (sam_gt_filter_iou)
    cfg.MODEL.SAM_GT_FILTER_IOU = 0.5
    # Whether to use text-based similarity for unknown (uk_sim)
    cfg.MODEL.UK_SIM = True
    # NC label loss: reweight matched queries using ow_gt_iou / max_prob / attr_soft_sim (loss_nc_labels)
    cfg.MODEL.USE_SIM_FOR_NC_LABEL = False
    # Disentangled==2: cross-attention injection from cls into reg for objectness (RCNNHead)
    cfg.MODEL.REG_AUG = True

    # Optimizer.
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0

    # OW EVALUATION
    cfg.TEST.PREV_INTRODUCED_CLS = 0
    cfg.TEST.CUR_INTRODUCED_CLS = 20
    cfg.TEST.PREV_CLASSES = ()  # previously seen classes
    cfg.TEST.MASK = 1  # 0: no mask, 1: mask unseen classes, 2: mask prev and unseen classes
    cfg.TEST.SCORE_THRESH = 0.15  # follow RandBox

    # Optional: make FPN return (fpn_features, bottom_up_features)
    # for debugging/custom usage. Keep False for default Detectron2 behavior.
    try:
        cfg.MODEL.FPN.RETURN_BOTTOM_UP = False
    except Exception:
        pass

    # CLIP ResNet backbone (my_clip_visionbackbone) options.
    # Used by `core.clip_backbone_d2.build_resnetclip_fpn_backbone`.
    from detectron2.config import CfgNode as CN

    cfg.MODEL.CLIP_BACKBONE = CN()
    cfg.MODEL.CLIP_BACKBONE.ENABLED = False
    # Freeze CLIP visual backbone by default (keep Detectron2 bottom_up trainable).
    cfg.MODEL.CLIP_BACKBONE.FREEZE = True
    cfg.MODEL.CLIP_BACKBONE.NAME = "CLIP_RN50"
    cfg.MODEL.CLIP_BACKBONE.OUT_INDICES = (0, 1, 2, 3)  # -> layer1/layer2/layer3/layer4
    cfg.MODEL.CLIP_BACKBONE.REGION_PROMPT_PATH = ""
    cfg.MODEL.CLIP_BACKBONE.PRETRAINED = ""  # empty = auto download to ~/.cache/clip

    # Optional: init OV-DQUO-style CLIP text classifier (text -> text embedding only).
    cfg.MODEL.OV_TEXTQUERY = CN()
    cfg.MODEL.OV_TEXTQUERY.ENABLED = False
    cfg.MODEL.OV_TEXTQUERY.TEXT_LEN = 15
    cfg.MODEL.OV_TEXTQUERY.PRETRAINED = ""  # empty = auto download
    cfg.MODEL.OV_TEXTQUERY.WILDCARD = "object"
