# 配置SSH 反向隧道

## ssh 反向命令参考

`ssh -N -R 6897:127.0.0.1:6897 root@192.168.13.186`

`ssh -N -R 6897:127.0.0.1:6897 root@192.168.13.197`

## ssh config配置

可以在 ~/.ssh/config 中添加以下内容。
```txt
Host 197-rf
  HostName 192.168.13.197
  User root
  RemoteForward 6897 127.0.0.1:6897
  ServerAliveInterval 60
  ServerAliveCountMax 3
  ExitOnForwardFailure yes

Host 197
  HostName 192.168.13.197
  User root
  ServerAliveInterval 60
  ServerAliveCountMax 3
```
由于remoteforward 会占用一个端口，所以不能同时维持多个session，建议将日常开发使用session 197，而将需要使用反向隧道的场景使用session 197-rf。

## chrome 反向






## clash 反向

我现在docker没有运行，但是我可以通过 ip addr 看到一个 docker0的网络，并且 ip route 执行的时候可以看到172.17.0.0/16  dev docker0  proto kernel scope link src 172.17.0.1 linkdown