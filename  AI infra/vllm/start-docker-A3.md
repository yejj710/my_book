# A3

```sh
#!/bin/bash
# start-docker-A3.sh — Atlas 800I A3 启动脚本（合并版）
# 用法: bash start-docker-A3.sh <image_id> <container_name>
# A3: 8 NPU = 16 chips（单卡双芯），davinci0-15

IMAGES_ID=${1:?Usage: bash start-docker-A3.sh <image_id> <container_name>}
NAME=${2:?Usage: bash start-docker-A3.sh <image_id> <container_name>}

# 若容器已存在则报错退出，避免误覆盖
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "error: container $NAME already exists. 若要重建请先 docker rm -f $NAME"
    exit 1
fi

docker run --name ${NAME} -it -d --net=host --shm-size=128g \
    --privileged=true \
    -w /home/yejj \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    --device=/dev/davinci0 \
    --device=/dev/davinci1 \
    --device=/dev/davinci2 \
    --device=/dev/davinci3 \
    --device=/dev/davinci4 \
    --device=/dev/davinci5 \
    --device=/dev/davinci6 \
    --device=/dev/davinci7 \
    --device=/dev/davinci8 \
    --device=/dev/davinci9 \
    --device=/dev/davinci10 \
    --device=/dev/davinci11 \
    --device=/dev/davinci12 \
    --device=/dev/davinci13 \
    --device=/dev/davinci14 \
    --device=/dev/davinci15 \
    --entrypoint=bash \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /home:/home -v /data:/data -v /mnt:/mnt \
    -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
    -v /root:/host_root \
    -v /root/.cache:/root/.cache \
    -e http_proxy=http://127.0.0.1:6897 -e https_proxy=http://127.0.0.1:6897 -e no_proxy=localhost,127.0.0.1 \
    ${IMAGES_ID}

```



