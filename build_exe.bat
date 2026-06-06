@echo off
chcp 65001 >nul
echo ========================================
echo  电磁波多层介质分析系统 - EXE打包工具
echo ========================================
echo.

echo [1/2] 安装依赖...
pip install numpy matplotlib pyinstaller -q

echo [2/2] 打包为EXE...
pyinstaller --onefile --windowed --name "电磁波多层介质分析系统" ^
    --hidden-import=matplotlib ^
    --hidden-import=tkinter ^
    --hidden-import=numpy ^
    --hidden-import=mpl_toolkits.mplot3d ^
    --collect-submodules=matplotlib ^
    em_wave_app.py

echo.
echo ========================================
echo  打包完成！
echo  EXE文件位置: dist\电磁波多层介质分析系统.exe
echo ========================================
pause
