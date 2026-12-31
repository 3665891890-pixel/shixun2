@echo off
rem Compatibility shim only: cmd.exe truncates prompts at newlines (for example
rem Markdown image attachments). Runner/Harness Bench must invoke dsh.exe.
"%~dp0dsh.exe" %*
exit /b %ERRORLEVEL%
