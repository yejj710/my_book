

如果只是临时验证，推荐直接创建测试分支进行测试：

```sh
git switch -c test-pr-123 <目标分支>   # 基于目标分支切出验证分支
git fetch origin pull/123/head:pr-123   # 拉取PR代码
git cherry-pick pr-123             # cherry-pick PR
```

