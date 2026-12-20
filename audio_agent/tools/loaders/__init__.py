"""工具实现加载器：每个 loader 导出 load() → 可执行工具实例。

延迟导入：模块本身不 import 重依赖；只有 load() 被调用时才 import/加载模型。
"""
