using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

internal static class Program
{
    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new WorkbenchWindow());
    }
}

internal sealed class WorkbenchWindow : Form
{
    private readonly Uri origin = new Uri("http://127.0.0.1:8765/");
    private readonly WebView2 web = new WebView2 { Dock = DockStyle.Fill };

    public WorkbenchWindow()
    {
        Text = "汇川应用助手";
        MinimumSize = new Size(500, 550);
        Size = new Size(1340, 900);
        StartPosition = FormStartPosition.CenterScreen;
        Controls.Add(web);
        Shown += async (sender, args) => await OpenWorkbench();
    }

    private async Task OpenWorkbench()
    {
        try
        {
            var workspace = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "..", ".."));
            var script = Path.Combine(workspace, "Start-Workbench.ps1");
            if (File.Exists(script))
            {
                using (var start = Process.Start(new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = "-NoProfile -ExecutionPolicy Bypass -File \"" + script + "\" -NoBrowser",
                    UseShellExecute = false,
                    CreateNoWindow = true
                }))
                {
                    await Task.Run(() => start.WaitForExit());
                }
            }
            var data = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                    "InovanceWorkbench", "WebView2");
            var environment = await CoreWebView2Environment.CreateAsync(null, data);
            await web.EnsureCoreWebView2Async(environment);
            web.CoreWebView2.NavigationStarting += (sender, args) =>
            {
                if (IsLocal(args.Uri)) return;
                args.Cancel = true;
                OpenExternal(args.Uri);
            };
            web.CoreWebView2.NewWindowRequested += (sender, args) =>
            {
                args.Handled = true;
                if (IsLocal(args.Uri)) web.CoreWebView2.Navigate(args.Uri);
                else OpenExternal(args.Uri);
            };
            web.CoreWebView2.Settings.AreHostObjectsAllowed = false;
            web.CoreWebView2.Navigate(origin.AbsoluteUri);
        }
        catch (Exception exception)
        {
            MessageBox.Show("工作台启动失败。\n" + exception.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private bool IsLocal(string address)
    {
        Uri uri;
        return Uri.TryCreate(address, UriKind.Absolute, out uri) &&
               uri.Scheme == origin.Scheme && uri.Host == origin.Host && uri.Port == origin.Port;
    }

    private static void OpenExternal(string address)
    {
        Uri uri;
        if (Uri.TryCreate(address, UriKind.Absolute, out uri) && uri.Scheme == "https")
            Process.Start(new ProcessStartInfo { FileName = uri.AbsoluteUri, UseShellExecute = true });
    }
}
