@echo off
echo Opening all SLAM trajectories in CloudCompare...
echo.

set CC="C:\Program Files\CloudCompare\CloudCompare.exe"
if not exist %CC% (
    echo CloudCompare not found at default location!
    echo Please install CloudCompare or update the path in this script.
    pause
    exit /b
)

echo Loading trajectories...
%CC% "00_ground_truth.ply" "01_No_Loop_Closure.ply" "02_KITTI_Baseline.ply" "03_KITTI_Freq_Fusion.ply" "04_KITTI360_Baseline.ply" "05_KITTI360_Freq_Fusion.ply" "06_MulRan_Baseline.ply" "07_MulRan_Freq_Fusion.ply" 
echo.
echo Done!
