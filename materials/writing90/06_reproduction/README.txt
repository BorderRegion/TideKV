核验与重算
在解压根目录运行python3 06_reproduction/verify_package.py，再运行python3 06_reproduction/recompute_core_tables.py。
均仅用标准库，不访问网络，不运行GPU，不改数据，不生成图或LaTeX。
第二条逐字节检查原数据provenance，重算72条服务计时、16个Waypoint窗口和8次浏览器运行，并与冻结derived.json完整比较。
完整构建记录：prepare_tidekv_materials_90.py需要私人仓库的固定提交、07_provenance/remote_metadata中的小文件、原始v1计划及inventory；传--repository/--snapshot/--output/--extras/--original-plan/--inventory。finish_materials90_build_record.py保留此次组装的本机路径，仅用于审计，不是便携验证入口。
08_archive中的实验启动脚本只作实现证据。复现实验应先读对应冻结协议、环境/模型/输入索引，另建输出目录，不能直接批量运行这些历史脚本。
Git冻结点见07_provenance/source_snapshot.json；包内归档是该提交的小型证据，不包含.git。大文件位置和哈希见remote_metadata及remote_artifact_locator。
