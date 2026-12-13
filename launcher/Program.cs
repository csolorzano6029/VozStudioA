using System.Diagnostics;
using System.Windows.Forms;

namespace VozStudioAILauncher;

internal static class Program
{
    private const string DefaultProjectRoot = @"c:\Users\csolo\Documents\microphone";

    [STAThread]
    private static int Main(string[] args)
    {
        string baseDir = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string projectRoot = Directory.Exists(Path.Combine(baseDir, ".venv"))
            ? baseDir
            : DefaultProjectRoot;

        string pythonwPath = Path.Combine(projectRoot, ".venv", "Scripts", "pythonw.exe");
        if (!File.Exists(pythonwPath))
        {
            MessageBox.Show(
                $"No se encontró el entorno virtual en:\n{pythonwPath}\n\nVerifica que la carpeta .venv esté en el directorio del proyecto.",
                "VozStudio AI — Error de inicio",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }

        var psi = new ProcessStartInfo
        {
            FileName = pythonwPath,
            WorkingDirectory = projectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add("-m");
        psi.ArgumentList.Add("app.main");
        foreach (string arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        Process.Start(psi);
        return 0;
    }
}
