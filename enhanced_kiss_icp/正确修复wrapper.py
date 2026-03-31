"""正确修复lcrnet_wrapper.py - 将方法插入到类内部"""

# 读取文件
with open('loop_closure/lcrnet_wrapper.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 找到_precompute_data_stack_mode方法
method_start_marker = '    def _precompute_data_stack_mode'
if method_start_marker not in content:
    print("ERROR: 找不到方法")
    exit(1)

# 提取方法代码
method_start_idx = content.find(method_start_marker)
method_code = content[method_start_idx:]

# 删除原位置的方法
content_without_method = content[:method_start_idx]

# 找到类结束的位置（在"# ============= 辅助函数 ============="之前）
helper_marker = '# ============= 辅助函数 ============='
helper_idx = content_without_method.find(helper_marker)

if helper_idx == -1:
    print("ERROR: 找不到辅助函数标记")
    exit(1)

# 在辅助函数标记之前插入方法
content_before_helper = content_without_method[:helper_idx]
content_after_helper = content_without_method[helper_idx:]

# 组合：类内容 + 方法 + 换行 + 辅助函数
new_content = content_before_helper + method_code + '\n\n' + content_after_helper

# 写回文件
with open('loop_closure/lcrnet_wrapper.py', 'w', encoding='utf-8') as f:
    f.write(new_content)

print("✓ 方法已正确插入到类内部")
print("✓ 文件已更新")
