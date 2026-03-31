"""修复lcrnet_wrapper.py的缩进问题"""

# 读取文件
with open('loop_closure/lcrnet_wrapper.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 找到最后一个return语句（在类内部）
last_return_in_class = -1
for i in range(len(lines) - 1, -1, -1):
    line = lines[i]
    # 找到类内部的return语句（有4个空格缩进）
    if line.strip().startswith('return') and line.startswith('    ') and not line.startswith('        '):
        last_return_in_class = i
        break

print(f"找到最后一个类内return在行 {last_return_in_class}: {lines[last_return_in_class].strip()}")

# 找到_precompute_data_stack_mode方法的开始
method_start = -1
for i in range(len(lines)):
    if 'def _precompute_data_stack_mode' in lines[i]:
        method_start = i
        break

if method_start == -1:
    print("ERROR: 找不到_precompute_data_stack_mode方法")
    exit(1)

print(f"找到方法定义在行 {method_start}")

# 提取方法代码（从method_start到文件末尾）
method_lines = lines[method_start:]

# 删除原来位置的方法
lines = lines[:method_start]

# 在last_return_in_class之后插入方法（确保在类内部）
# 找到合适的插入位置：在voxel_downsample函数之前
insert_pos = last_return_in_class + 1

# 插入方法
lines = lines[:insert_pos] + ['\n'] + method_lines + lines[insert_pos:]

# 写回文件
with open('loop_closure/lcrnet_wrapper.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print(f"✓ 方法已移动到行 {insert_pos}")
print("✓ 文件已更新")
