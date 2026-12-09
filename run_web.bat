@echo off
set "PATH=C:\ProgramData\Anaconda3;C:\ProgramData\Anaconda3\Library\mingw-w64\bin;C:\ProgramData\Anaconda3\Library\usr\bin;C:\ProgramData\Anaconda3\Library\bin;C:\ProgramData\Anaconda3\Scripts;%PATH%"
echo Starting Sentiment Analysis Web UI at http://127.0.0.1:5000 ...
python "%~dp0app.py"
