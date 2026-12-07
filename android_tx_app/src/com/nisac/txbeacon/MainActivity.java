package com.nisac.txbeacon;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.net.wifi.WifiInfo;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.lang.reflect.Method;

public class MainActivity extends Activity {
    private TextView statusView;
    private TextView statsView;
    private TextView infoView;
    private EditText hostInput;
    private Button toggleBtn;
    private Button batteryBtn;
    private Button btn50, btn100, btn200;

    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private final Runnable uiTicker = new Runnable() {
        @Override
        public void run() {
            updateUi();
            uiHandler.postDelayed(this, 350);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        requestNotifPermissionIfNeeded();
        ensureServiceStarted(null);
        handleIntentExtras(getIntent());
        uiHandler.post(uiTicker);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        handleIntentExtras(intent);
    }

    private void requestNotifPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= 33) {
            try {
                Method m = Activity.class.getMethod("requestPermissions", String[].class, int.class);
                m.invoke(this, new Object[]{new String[]{"android.permission.POST_NOTIFICATIONS"}, 101});
            } catch (Exception ignored) {
            }
        }
    }

    private void ensureServiceStarted(String action) {
        Intent svc = new Intent(this, BeaconService.class);
        if (action != null) svc.setAction(action);
        if (hostInput != null) {
            String h = hostInput.getText().toString().trim();
            if (!h.isEmpty()) svc.putExtra("host", h);
        }
        svc.putExtra("rate", BeaconService.rateHz);

        if (Build.VERSION.SDK_INT >= 26) {
            try {
                Method m = Context.class.getMethod("startForegroundService", Intent.class);
                m.invoke(this, svc);
                return;
            } catch (Exception ignored) {
            }
        }
        startService(svc);
    }

    private void handleIntentExtras(Intent intent) {
        if (intent == null) return;
        String host = intent.getStringExtra("host");
        if (host != null && !host.trim().isEmpty()) {
            BeaconService.targetHost = host.trim();
            if (hostInput != null) hostInput.setText(BeaconService.targetHost);
        }
        int r = intent.getIntExtra("rate", -1);
        if (r >= 20 && r <= 200) {
            BeaconService.rateHz = r;
        }
        if (intent.getBooleanExtra("autostart", false)) {
            ensureServiceStarted(BeaconService.ACTION_START_TX);
        }
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#06090F"));
        root.setPadding(48, 72, 48, 48);

        TextView title = new TextView(this);
        title.setText("WiSAC // TX BEACON v2.2");
        title.setTextColor(Color.parseColor("#38BDF8"));
        title.setTextSize(20);
        title.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("Background Foreground-Service • Runs Screen-Locked • :8081");
        sub.setTextColor(Color.parseColor("#94A3B8"));
        sub.setTextSize(12);
        sub.setTypeface(Typeface.MONOSPACE);
        sub.setPadding(0, 8, 0, 32);
        root.addView(sub);

        statusView = new TextView(this);
        statusView.setText("● STANDBY");
        statusView.setTextColor(Color.parseColor("#FBBF24"));
        statusView.setTextSize(22);
        statusView.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        statusView.setPadding(0, 8, 0, 10);
        root.addView(statusView);

        statsView = new TextView(this);
        statsView.setText("PACKETS: 0  |  RATE: 60 Hz");
        statsView.setTextColor(Color.parseColor("#F1F5F9"));
        statsView.setTextSize(15);
        statsView.setTypeface(Typeface.MONOSPACE);
        statsView.setPadding(0, 0, 0, 28);
        root.addView(statsView);

        TextView hostLbl = new TextView(this);
        hostLbl.setText("TARGET IP (ROUTER / BROADCAST):");
        hostLbl.setTextColor(Color.parseColor("#94A3B8"));
        hostLbl.setTextSize(12);
        hostLbl.setTypeface(Typeface.MONOSPACE);
        root.addView(hostLbl);

        hostInput = new EditText(this);
        hostInput.setText(BeaconService.targetHost);
        hostInput.setTextColor(Color.parseColor("#38BDF8"));
        hostInput.setBackgroundColor(Color.parseColor("#0F172A"));
        hostInput.setTypeface(Typeface.MONOSPACE);
        hostInput.setInputType(InputType.TYPE_CLASS_TEXT);
        hostInput.setPadding(24, 22, 24, 22);
        root.addView(hostInput);

        TextView rateLbl = new TextView(this);
        rateLbl.setText("TX PACKET RATE (PRF):");
        rateLbl.setTextColor(Color.parseColor("#94A3B8"));
        rateLbl.setTextSize(12);
        rateLbl.setTypeface(Typeface.MONOSPACE);
        rateLbl.setPadding(0, 28, 0, 12);
        root.addView(rateLbl);

        LinearLayout rateRow = new LinearLayout(this);
        rateRow.setOrientation(LinearLayout.HORIZONTAL);
        btn50 = makeRateButton(50);
        btn100 = makeRateButton(60);
        btn200 = makeRateButton(100);
        rateRow.addView(btn50);
        rateRow.addView(btn100);
        rateRow.addView(btn200);
        root.addView(rateRow);

        toggleBtn = new Button(this);
        toggleBtn.setText("▶  START TX BEACON");
        toggleBtn.setTextSize(17);
        toggleBtn.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        toggleBtn.setTextColor(Color.parseColor("#06090F"));
        toggleBtn.setBackgroundColor(Color.parseColor("#34D399"));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.topMargin = 40;
        toggleBtn.setLayoutParams(lp);
        toggleBtn.setPadding(24, 34, 24, 34);
        toggleBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (BeaconService.txRunning.get()) {
                    ensureServiceStarted(BeaconService.ACTION_STOP_TX);
                } else {
                    String h = hostInput.getText().toString().trim();
                    BeaconService.targetHost = h.isEmpty() ? "192.168.100.1" : h;
                    ensureServiceStarted(BeaconService.ACTION_START_TX);
                }
            }
        });
        root.addView(toggleBtn);

        batteryBtn = new Button(this);
        batteryBtn.setText("⚡ ALLOW BACKGROUND (DISABLE BATTERY OPT)");
        batteryBtn.setTextSize(12);
        batteryBtn.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        batteryBtn.setTextColor(Color.parseColor("#FBBF24"));
        batteryBtn.setBackgroundColor(Color.parseColor("#0F172A"));
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        blp.topMargin = 22;
        batteryBtn.setLayoutParams(blp);
        batteryBtn.setPadding(20, 24, 20, 24);
        batteryBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                requestIgnoreBatteryOptimizations();
            }
        });
        root.addView(batteryBtn);

        Button exitBtn = new Button(this);
        exitBtn.setText("STOP BACKGROUND SERVICE & EXIT");
        exitBtn.setTextSize(12);
        exitBtn.setTypeface(Typeface.MONOSPACE);
        exitBtn.setTextColor(Color.parseColor("#94A3B8"));
        exitBtn.setBackgroundColor(Color.parseColor("#0B111C"));
        LinearLayout.LayoutParams elp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        elp.topMargin = 16;
        exitBtn.setLayoutParams(elp);
        exitBtn.setPadding(16, 20, 16, 20);
        exitBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent stop = new Intent(MainActivity.this, BeaconService.class);
                stop.setAction(BeaconService.ACTION_STOP_SERVICE);
                startService(stop);
                finish();
            }
        });
        root.addView(exitBtn);

        infoView = new TextView(this);
        infoView.setTextColor(Color.parseColor("#94A3B8"));
        infoView.setTextSize(12);
        infoView.setTypeface(Typeface.MONOSPACE);
        infoView.setPadding(0, 32, 0, 0);
        root.addView(infoView);

        setContentView(root);
        refreshRateButtons();
    }

    private void requestIgnoreBatteryOptimizations() {
        if (Build.VERSION.SDK_INT >= 23) {
            try {
                Intent intent = new Intent("android.settings.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS");
                intent.setData(Uri.parse("package:" + getPackageName()));
                startActivity(intent);
            } catch (Exception e) {
                try {
                    startActivity(new Intent(Settings.ACTION_SETTINGS));
                } catch (Exception ignored) {
                }
            }
        }
    }

    private boolean isBatteryUnrestricted() {
        if (Build.VERSION.SDK_INT < 23) return true;
        try {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                Method m = PowerManager.class.getMethod("isIgnoringBatteryOptimizations", String.class);
                return Boolean.TRUE.equals(m.invoke(pm, getPackageName()));
            }
        } catch (Exception ignored) {
        }
        return false;
    }

    private Button makeRateButton(final int hz) {
        Button b = new Button(this);
        b.setText(hz + " Hz");
        b.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        lp.setMargins(6, 0, 6, 0);
        b.setLayoutParams(lp);
        b.setGravity(Gravity.CENTER);
        b.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                BeaconService.rateHz = hz;
                refreshRateButtons();
            }
        });
        return b;
    }

    private void refreshRateButtons() {
        styleRateBtn(btn50, BeaconService.rateHz == 50);
        styleRateBtn(btn100, BeaconService.rateHz == 60);
        styleRateBtn(btn200, BeaconService.rateHz == 100);
    }

    private void styleRateBtn(Button b, boolean active) {
        b.setBackgroundColor(Color.parseColor(active ? "#38BDF8" : "#0F172A"));
        b.setTextColor(Color.parseColor(active ? "#06090F" : "#F1F5F9"));
    }

    private void updateUi() {
        boolean active = BeaconService.txRunning.get();
        statusView.setText(active ? "● TX ACTIVE (BACKGROUND OK)" : "● STANDBY (SERVICE LIVE)");
        statusView.setTextColor(Color.parseColor(active ? "#34D399" : "#FBBF24"));
        statsView.setText("PACKETS: " + BeaconService.packetsSent.get() + "  |  RATE: " + BeaconService.rateHz + " Hz");
        toggleBtn.setText(active ? "■  STOP TX BEACON" : "▶  START TX BEACON");
        toggleBtn.setBackgroundColor(Color.parseColor(active ? "#F43F5E" : "#34D399"));
        refreshRateButtons();

        if (isBatteryUnrestricted()) {
            batteryBtn.setText("✓ UNRESTRICTED BACKGROUND ENABLED");
            batteryBtn.setTextColor(Color.parseColor("#34D399"));
        } else {
            batteryBtn.setText("⚡ ALLOW BACKGROUND (DISABLE BATTERY OPT)");
            batteryBtn.setTextColor(Color.parseColor("#FBBF24"));
        }

        String ipStr = "Wi-Fi: disconnected";
        WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        if (wm != null) {
            WifiInfo wi = wm.getConnectionInfo();
            if (wi != null && wi.getIpAddress() != 0) {
                int ip = wi.getIpAddress();
                ipStr = String.format(
                        "Wi-Fi IP: %d.%d.%d.%d | RSSI: %d dBm\nRemote API: http://%d.%d.%d.%d:%d/status\nYou can lock screen — TX keeps running.",
                        (ip & 0xff), (ip >> 8 & 0xff), (ip >> 16 & 0xff), (ip >> 24 & 0xff),
                        wi.getRssi(),
                        (ip & 0xff), (ip >> 8 & 0xff), (ip >> 16 & 0xff), (ip >> 24 & 0xff),
                        BeaconService.HTTP_CONTROL_PORT);
            }
        }
        infoView.setText(ipStr);
    }

    @Override
    protected void onDestroy() {
        // Keep BeaconService running in background when screen locks or activity closes!
        uiHandler.removeCallbacks(uiTicker);
        super.onDestroy();
    }
}
