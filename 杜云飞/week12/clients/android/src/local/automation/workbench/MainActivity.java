package local.automation.workbench;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

public final class MainActivity extends Activity {
    private static final String HOME_URL = "http://127.0.0.1:8765/";
    private static final int MICROPHONE = 1;
    private static final int EXPORT = 2;
    private static final int AUDIO_FILE = 3;
    private WebView web;
    private PermissionRequest microphoneRequest;
    private ValueCallback<Uri[]> audioCallback;
    private String markdownText;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(0xff112743);
        getWindow().setNavigationBarColor(0xff112743);
        web = new WebView(this);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(true);
        settings.setSupportMultipleWindows(false);
        web.addJavascriptInterface(new ExportBridge(), "AutomationAndroid");
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (local(uri)) return false;
                if ("https".equals(uri.getScheme())) {
                    try {startActivity(new Intent(Intent.ACTION_VIEW, uri));}
                    catch (android.content.ActivityNotFoundException ignored) {
                        Toast.makeText(MainActivity.this, "此设备没有可用的浏览器", Toast.LENGTH_SHORT).show();
                    }
                }
                return true;
            }

            @Override public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) showConnectionPage();
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest request) {
                if (!local(request.getOrigin()) || !Arrays.asList(request.getResources())
                        .contains(PermissionRequest.RESOURCE_AUDIO_CAPTURE)) {
                    request.deny();
                } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    grantMicrophone(request);
                } else {
                    microphoneRequest = request;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE);
                }
            }

            @Override public void onPermissionRequestCanceled(PermissionRequest request) {
                if (microphoneRequest == request) microphoneRequest = null;
            }

            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (audioCallback != null) audioCallback.onReceiveValue(null);
                audioCallback = callback;
                boolean sound = false;
                for (String type : params.getAcceptTypes()) {
                    if (type.startsWith("audio/")) sound = true;
                }
                Intent audio = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(sound ? "audio/*" : "*/*")
                        .addCategory(Intent.CATEGORY_OPENABLE);
                try { startActivityForResult(audio, AUDIO_FILE); }
                catch (android.content.ActivityNotFoundException ignored) {
                    audioCallback.onReceiveValue(null);
                    audioCallback = null;
                }
                return true;
            }
        });
        connect();
    }

    private void connect() {
        setContentView(web);
        web.loadUrl(HOME_URL);
    }

    private void showConnectionPage() {
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (24 * getResources().getDisplayMetrics().density);
        panel.setPadding(padding, padding, padding, padding);
        TextView title = new TextView(this);
        title.setTextSize(20);
        title.setText("本地服务未连接");
        panel.addView(title);
        TextView details = new TextView(this);
        details.setText("在电脑启动汇川应用助手并连接此设备，再运行 adb reverse tcp:8765 tcp:8765。");
        panel.addView(details);
        Button retry = new Button(this);
        retry.setText("重新连接");
        retry.setOnClickListener(view -> connect());
        panel.addView(retry);
        setContentView(panel);
    }

    private static boolean local(Uri uri) {
        return "http".equals(uri.getScheme()) && "127.0.0.1".equals(uri.getHost()) && uri.getPort() == 8765;
    }

    private void grantMicrophone(PermissionRequest request) {
        request.grant(new String[]{PermissionRequest.RESOURCE_AUDIO_CAPTURE});
    }

    @Override public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grants) {
        super.onRequestPermissionsResult(requestCode, permissions, grants);
        if (requestCode != MICROPHONE || microphoneRequest == null) return;
        if (grants.length > 0 && grants[0] == PackageManager.PERMISSION_GRANTED) grantMicrophone(microphoneRequest);
        else microphoneRequest.deny();
        microphoneRequest = null;
    }

    public final class ExportBridge {
        @JavascriptInterface public void saveMarkdown(String filename, String text) {
            runOnUiThread(() -> {
                if (!local(Uri.parse(web.getUrl())) || text == null || text.length() > 1_000_000) return;
                markdownText = text;
                Intent save = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("text/markdown")
                        .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE, filename);
                startActivityForResult(save, EXPORT);
            });
        }
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent result) {
        super.onActivityResult(requestCode, resultCode, result);
        if (requestCode == AUDIO_FILE && audioCallback != null) {
            audioCallback.onReceiveValue(resultCode == RESULT_OK && result != null && result.getData() != null
                    ? new Uri[]{result.getData()} : null);
            audioCallback = null;
        }
        if (requestCode != EXPORT || markdownText == null) return;
        if (resultCode == RESULT_OK && result != null && result.getData() != null) {
            try (OutputStream output = getContentResolver().openOutputStream(result.getData(), "wt")) {
                if (output == null) throw new IOException("File unavailable");
                output.write(markdownText.getBytes(StandardCharsets.UTF_8));
                Toast.makeText(this, "Markdown 已保存", Toast.LENGTH_SHORT).show();
            } catch (IOException exception) {
                Toast.makeText(this, "无法保存 Markdown", Toast.LENGTH_LONG).show();
            }
        }
        markdownText = null;
    }

    @Override public void onBackPressed() {
        if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }
}
