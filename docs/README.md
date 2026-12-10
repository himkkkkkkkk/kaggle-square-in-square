# 文档索引

## 使用与架构

- [搜索工作区与接口](search/README.md)
- [搜索算法优化记录](search/OPTIMIZATION.md)
- [可视化工具](visualizer.md)
- [正负案例驱动的演化原型](contrastive_evolution/README.md)
- [Loop Agent 项目展示](contrastive_evolution/PROJECT_PRESENTATION.md)

## 分析报告

- [模块化偏好 Agent 设计](analysis/modular_preference_agent_design.md)
- [正方形装箱文章分析](analysis/square_packing_article_report.md)
- [1129 + Full-200 + Final-200 连续演化图](analysis/server_unified_evolution_figures.md)
- [Final-200 服务器运行演化图](analysis/final_200_evolution_figures.md)
- [20 轮算法组成与复杂度演化图](analysis/evolution_figures.md)
- [1..1000 扩展评估](contrastive_evolution/ANALYSIS_1_1000.md)
- [20 轮演化分析](contrastive_evolution/ANALYSIS_20_ROUNDS.md)
- [当前算法历史快照说明](results/current_algorithm.md)

## 部署

- [项目部署文档](deployment/项目部署文档.md)
- [镜像介绍文档](deployment/镜像介绍文档.md)

## 路径约定

可维护代码位于 `code/`，原始数据位于 `data/`，独立日志位于 `log/`，实验快照位于 `results/`。历史快照中的源码、日志和分析文档不拆散，以保证每次实验可以独立追溯。静态图像统一放入 `graphic/`，部署资产位于 `deployment/`。
