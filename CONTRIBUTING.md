# 贡献指南

感谢你对 avhark 感兴趣！无论是修 bug、加特性还是改文档，都很欢迎。

## 开发环境

```bash
git clone https://github.com/HuggingNobody/avhark.git
cd avhark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # 纯 NumPy 开发
pip install -e ".[dev,torch]"    # 需要跑深度模型测试时
pre-commit install
```

## 开发准则

- **纯 NumPy 优先**：核心算法（特征、融合、解码、聚类、指标）不应引入 torch。
  凡是需要 torch 的东西都放进 `avhark/models/`，并保证 `import avhark` 不触发
  torch 导入。
- **测试跟着代码走**：新增或修改行为时补上测试，`tests/` 尽量与模块一一对应。
- **保持接口简单**：公开函数以 NumPy 数组进出，避免隐式全局状态。

## 提交前自检

```bash
ruff check .
ruff format .
mypy
pytest
```

上述全部通过后再发 PR。CI 会在 Python 3.10 / 3.11 / 3.12 上重跑，并额外跑一个
CPU 版 torch 的完整测试。

## 提交信息

小步提交，一次只做一件事。信息简洁清楚即可，中英文皆可。

## 行为准则

参与本项目即表示你同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
