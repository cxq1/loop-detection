@echo off
REM SLAM实验运行脚本 - Windows版本

echo ================================================================================
echo SLAM实验 - 使用训练好的频域融合模型
echo ================================================================================
echo.

REM 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python
    pause
    exit /b 1
)

echo [1/3] 检查依赖...
python -c "import numpy, torch, open3d, yaml, tqdm, matplotlib, pandas" 2>nul
if errorlevel 1 (
    echo 缺少依赖，正在安装...
    pip install numpy scipy torch open3d pyyaml tqdm matplotlib pandas
)

echo.
echo [2/3] 检查模型文件...
if not exist "..\outputs\freq_fusion_doc1_config_20260216_131352\best_model.pth" (
    echo 错误: 模型文件不存在
    echo 路径: ..\outputs\freq_fusion_doc1_config_20260216_131352\best_model.pth
    pause
    exit /b 1
)
echo 模型文件存在: best_model.pth

echo.
echo [3/3] 运行SLAM实验...
echo.
echo 选择实验类型:
echo   1. 单序列测试 (KITTI 05, 约10-15分钟)
echo   2. 完整对比实验 (序列05+06+07, 约1-2小时)
echo   3. 快速测试 (仅前100帧)
echo.
set /p choice="请选择 (1/2/3): "

if "%choice%"=="1" goto single
if "%choice%"=="2" goto comparison
if "%choice%"=="3" goto quick
echo 无效选择
pause
exit /b 1

:single
echo.
echo 运行单序列测试 (KITTI 05)...
python experiments\run_kitti_slam.py --sequence 05 --config config\slam_config.yaml --output results\seq05
goto end

:comparison
echo.
echo 运行完整对比实验...
python experiments\run_comparison.py --sequences 05 06 07 --config_dir config --output results\comparison
goto end

:quick
echo.
echo 运行快速测试 (前100帧)...
python experiments\run_kitti_slam.py --sequence 05 --config config\slam_config.yaml --output results\quick_test --max_frames 100
goto end

:end
echo.
echo ================================================================================
echo 实验完成！
echo ================================================================================
echo.
echo 查看结果:
if "%choice%"=="1" (
    echo   - 轨迹: results\seq05\seq05_trajectory.txt
    echo   - 评估: results\seq05\seq05_results.yaml
    echo   - 图表: results\seq05\*.png
) else if "%choice%"=="2" (
    echo   - 对比表格: results\comparison\comparison_table.md
    echo   - 对比图表: results\comparison\*.png
) else (
    echo   - 快速测试: results\quick_test\
)
echo.
pause
