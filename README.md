# SX-CH-004 V14 研究复现包

[AI 阅读索引（llms.txt）](https://raw.githubusercontent.com/xwdyyds123/sx-ch-004-v14-research/main/llms.txt) · [策略源码](https://raw.githubusercontent.com/xwdyyds123/sx-ch-004-v14-research/main/v14/policy.py) · [回测结果（CSV）](https://raw.githubusercontent.com/xwdyyds123/sx-ch-004-v14-research/main/runs/a-v14-five-20261217T104830936330Z/scenarios.csv) · [研究报告（PDF）](https://raw.githubusercontent.com/xwdyyds123/sx-ch-004-v14-research/main/report/%E8%AE%BA%E6%96%87%E7%89%88/%E7%A0%94%E7%A9%B6%E6%8A%A5%E5%91%8A-A%E5%80%99%E9%80%89.pdf)

本仓库公开提供原版 V14 候选的研究复现材料，包括代码、冻结结果、数据来源记录、121 项输入文件及来源归档。研究仍标记为历史候选；本仓库不表示 SX-CH-004 已通过 A 级认证。

## Docker 复现

已在 Windows 主机的 Docker Desktop 上，使用 Linux/amd64 容器完成无网络运行验证。Docker 镜像从锁定的依赖轮子重新构建，运行时禁网；对照 40 条执行路径的权重、数量、权益和指定统计结果均为零差异。详细运行日志和机器可读比较结果见 `dist/docker-validation/`。

在 Windows PowerShell 中，从仓库根目录运行：

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links .deps\wheels -r v1-requirements.txt
docker pull --platform linux/amd64 python:3.14.2-slim@sha256:1a3c6dbfd2173971abba880c3cc2ec4643690901f6ad6742d0827bae6cefc925
.\.venv\Scripts\python.exe -B -m v14.stage dist/docker-validation-input
docker build --network none --platform linux/amd64 -f dist/docker-validation-input/build/V14.Dockerfile -t sx-ch-004-v14:repro dist/docker-validation-input/build
.\report\run_offline.ps1 -Image sx-ch-004-v14:repro
```

第一次 `docker pull` 需要访问 Docker Hub；依赖安装、镜像构建及容器运行均可断网完成。运行脚本先核对 `v14/inputs.json` 的 SHA-256，再创建独立数据副本；参考结果不会被覆写。建议使用 8 核以上、16 GiB 内存的 Docker 环境。

## 文件与数据

- `v14/inputs.json`：正式复跑所需 121 项输入及各自 SHA-256。
- `data/`、`raw/`、`runs/`、`v14-results/`、`trial-curves.csv.gz`：运行输入和历史证据。
- `dist/provenance-004/`：原始来源归档、分钟级数据、重建记录与独立核验结果。
- `.deps/wheels/`：锁定 Python 依赖的 Windows 与 Linux 轮子，供离线安装。
- `V14复现说明.md`、`V14数据与执行复核.md`、`report/论文版/`：复现、数据限制与研究报告。

来源、许可和外发限制逐项记录于 `V14数据与执行复核.md`。本次公开展示不表示取得第三方数据的额外授权。私密提交邮件草稿和个人手机号不包含在内。
