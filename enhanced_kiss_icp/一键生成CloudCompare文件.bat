@echo off
echo ================================================================================
echo 一键生成CloudCompare对比文件
echo ================================================================================

echo.
echo 这将生成用于CloudCompare可视化对比的轨迹文件
echo 包括: Ground Truth, Baseline (原始KISS-ICP), Enhanced (频域融合优化版)
echo.

echo [步骤1/2] 运行Baseline实验 (原始KISS-ICP)...
echo 预计时间: 10-15分钟
echo.
python baseline_experiment.py
if errorlevel 1 (
    echo.
    echo 错误: Baseline实验失败
    pause
    exit /b 1
)

echo.
echo [步骤2/2] 导出CloudCompare格式...
echo.
python 导出CloudCompare格式.py
if errorlevel 1 (
    echo.
    echo 错误: 导出失败
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo 完成! CloudCompare文件已生成
echo ================================================================================
echo.
echo 文件位置: results\cloudcompare\
echo.
echo 生成的文件:
echo   [黑色] ground_truth.ply              - 真实轨迹
echo   [蓝色] baseline_kiss_icp.ply         - 原始KISS-ICP (无回环)
echo   [红色] enhanced_frequency_fusion.ply - 频域融合优化版 (有回环)
echo.
echo 使用方法:
echo   1. 打开CloudCompare软件
echo   2. 拖入上述3个.ply文件
echo   3. 查看3D轨迹对比效果
echo.
echo 详细说明请查看: CloudCompare对比指南.md
echo.
pause
