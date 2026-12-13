Set objShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
strDir = fso.GetParentFolderName(WScript.ScriptFullName)
strArgs = ""
For Each arg In WScript.Arguments
    strArgs = strArgs & " " & Chr(34) & arg & Chr(34)
Next
strCmd = Chr(34) & strDir & "\.venv\Scripts\pythonw.exe" & Chr(34) & " -m app.main" & strArgs
objShell.CurrentDirectory = strDir
objShell.Run strCmd, 0, False
