# Squares in Squares 可视化调试工具

本地 React + TypeScript + Vite + Tailwind 工具：导入 `submission.csv` 或 `{"n": [[x, y, angle], ...]}` JSON → 选择 n → 查看旋转布局与包围正方形 → 缩放/平移/选中/pair 跳转 → 导出 PNG 与当前 n 的原始精度 CSV。

源码位于 `code/visualizer/`，手工导出的静态图片可统一保存到仓库根目录的 `graphic/`。

## 命令

从仓库根目录运行：

```bash
npm --prefix code/visualizer ci
npm --prefix code/visualizer run dev
```

检查与构建：

```bash
npm --prefix code/visualizer run test
npm --prefix code/visualizer run typecheck
npm --prefix code/visualizer run build
```

生成用于手工拖放验收的 CSV 夹具：

```bash
npm --prefix code/visualizer run fixtures
```

夹具写入 `code/visualizer/fixtures/`，该目录已被忽略，不属于静态图像目录。
