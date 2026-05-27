BENCHMARK=${BENCHMARK:-"M-OWODB"}  # M-OWODB or S-OWODB
PORT=${PORT:-"50210"}
# Torch 1.10 tensorboard expects stdlib distutils.version.
#   python train_net.py --num-gpus 2 --dist-url tcp://127.0.0.1:${PORT} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml
python train_net.py --num-gpus 2 --dist-url tcp://127.0.0.1:${PORT} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml MODEL.OBJ_THRESH=0.1

python train_net.py --num-gpus 2 --dist-url tcp://127.0.0.1:${PORT} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml MODEL.OBJ_THRESH=0.3

python train_net.py --num-gpus 2 --dist-url tcp://127.0.0.1:${PORT} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml MODEL.OBJ_THRESH=0.4
