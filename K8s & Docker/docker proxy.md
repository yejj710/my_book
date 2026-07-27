# docker 代理配置

**假设**

- 当前 shell 已有代理：`http_proxy=http://127.0.0.1:6897`、`https_proxy=http://127.0.0.1:6897`
- 但 Docker daemon 不会自动继承你当前 shell 的代理变量，所以 `docker pull` 仍直连
- `~/.docker/config.json` 目前不存在，没有 Docker client 代理配置
- `/etc/systemd/system/docker.service.d` 目录不存在，说明大概率还没给 Docker daemon 配 systemd 代理

所以优先配置 **Docker daemon 代理**。

**推荐配置**
在 宿主机上执行：

```
sudo mkdir -p /etc/systemd/system/docker.service.d

sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf >/dev/null <<'EOF'
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:6897"
Environment="HTTPS_PROXY=http://127.0.0.1:6897"
Environment="NO_PROXY=localhost,127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
EOF

sudo systemctl daemon-reload
sudo systemctl restart docker
```

验证 Docker daemon 是否吃到代理：

```
systemctl show docker --property=Environment
docker info | grep -i proxy
```

# 取消代理配置

取消 Docker daemon 代理配置：

```
sudo rm /etc/systemd/system/docker.service.d/http-proxy.conf
sudo systemctl daemon-reload
sudo systemctl restart docker
```

确认已经取消：

```
systemctl show docker --property=Environment
docker info | grep -i proxy
```

如果 `Environment=` 后面没有 `HTTP_PROXY/HTTPS_PROXY`，并且 `docker info` 没有 proxy 相关输出，就取消干净了。

如果还配过 Docker client 代理，也删这个文件里的 `proxies` 配置即可：

```
cat ~/.docker/config.json
```

或者整个文件只是代理配置的话：

```
rm ~/.docker/config.json
```
