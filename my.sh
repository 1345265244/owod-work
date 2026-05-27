BENCHMARK=${BENCHMARK:-"S-OWODB"}  # M-OWODB or S-OWODB
PORT=${PORT:-"50211"}
python train_net.py --num-gpus 2 --dist-url tcp://127.0.0.1:${PORT} --task ${BENCHMARK}/t1 --config-file configs/${BENCHMARK}/t1.yaml
