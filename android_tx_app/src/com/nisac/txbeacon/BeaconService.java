package com.nisac.txbeacon;

import android.app.Notification;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

public class BeaconService extends Service {
    public static final int UDP_PORT = 5500;
    public static final int DISCOVERY_PORT = 5501;
    public static final int HTTP_CONTROL_PORT = 8081;
    public static final String ACTION_START_TX = "com.nisac.txbeacon.START_TX";
    public static final String ACTION_STOP_TX = "com.nisac.txbeacon.STOP_TX";
    public static final String ACTION_STOP_SERVICE = "com.nisac.txbeacon.STOP_SERVICE";

    private static final String CHANNEL_ID = "wisac_tx_channel";
    private static final int NOTIF_ID = 1001;
    private static final int FGS_TYPE_DATA_SYNC = 1; // ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC

    public static final AtomicBoolean serviceRunning = new AtomicBoolean(false);
    public static final AtomicBoolean txRunning = new AtomicBoolean(false);
    public static final AtomicLong packetsSent = new AtomicLong(0);
    public static volatile int rateHz = 60;
    public static volatile String targetHost = "192.168.100.1";

    private Thread txThread;
    private Thread discoveryThread;
    private ServerSocket httpServer;
    private Thread httpThread;
    private WifiManager.WifiLock wifiLock;
    private PowerManager.WakeLock wakeLock;

    @Override
    public void onCreate() {
        super.onCreate();
        serviceRunning.set(true);

        WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
        if (wm != null) {
            wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "WiSAC:BgWifiLock");
            wifiLock.setReferenceCounted(false);
        }
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WiSAC:BgWakeLock");
            wakeLock.setReferenceCounted(false);
        }

        ensureNotificationChannel();
        promoteToForeground(buildNotification());
        detectGatewayIp();
        startHttpControlServer();
        startDiscoveryAnnouncer();
    }

    private void detectGatewayIp() {
        try {
            WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            if (wm != null && wm.getDhcpInfo() != null && wm.getDhcpInfo().gateway != 0) {
                int gw = wm.getDhcpInfo().gateway;
                targetHost = String.format("%d.%d.%d.%d",
                        (gw & 0xff), (gw >> 8 & 0xff), (gw >> 16 & 0xff), (gw >> 24 & 0xff));
            }
        } catch (Exception ignored) {
        }
    }

    private void startDiscoveryAnnouncer() {
        discoveryThread = new Thread(new Runnable() {
            @Override
            public void run() {
                DatagramSocket sock = null;
                try {
                    sock = new DatagramSocket();
                    sock.setBroadcast(true);
                    InetAddress bcast = InetAddress.getByName("255.255.255.255");
                    String model = (Build.MODEL != null ? Build.MODEL : "Android").replace("\"", "");
                    while (serviceRunning.get()) {
                        try {
                            detectGatewayIp();
                            String msg = "{\"wisac_tx\":1,\"model\":\"" + model
                                    + "\",\"port\":" + HTTP_CONTROL_PORT
                                    + ",\"running\":" + txRunning.get()
                                    + ",\"rate_hz\":" + rateHz
                                    + ",\"sent\":" + packetsSent.get() + "}";
                            byte[] data = msg.getBytes(StandardCharsets.UTF_8);
                            sock.send(new DatagramPacket(data, data.length, bcast, DISCOVERY_PORT));
                            // Also send to subnet broadcast (e.g. 192.168.100.255) for routers that drop 255.255.255.255
                            String[] parts = targetHost.split("\\.");
                            if (parts.length == 4) {
                                InetAddress sub = InetAddress.getByName(
                                        parts[0] + "." + parts[1] + "." + parts[2] + ".255");
                                sock.send(new DatagramPacket(data, data.length, sub, DISCOVERY_PORT));
                            }
                        } catch (Exception ignored) {
                        }
                        Thread.sleep(4000);
                    }
                } catch (Exception ignored) {
                } finally {
                    if (sock != null) sock.close();
                }
            }
        }, "WiSAC-BG-DISCOVERY");
        discoveryThread.setDaemon(true);
        discoveryThread.start();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null) {
            String host = intent.getStringExtra("host");
            if (host != null && !host.trim().isEmpty()) {
                targetHost = host.trim();
            }
            int r = intent.getIntExtra("rate", -1);
            if (r >= 20 && r <= 200) {
                rateHz = r;
            }
            String action = intent.getAction();
            if (ACTION_START_TX.equals(action)) {
                startTx();
            } else if (ACTION_STOP_TX.equals(action)) {
                stopTx();
            } else if (ACTION_STOP_SERVICE.equals(action)) {
                stopTx();
                stopSelf();
                return START_NOT_STICKY;
            }
        }
        updateNotification();
        return START_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        serviceRunning.set(false);
        stopTx();
        if (discoveryThread != null) discoveryThread.interrupt();
        try {
            if (httpServer != null) httpServer.close();
        } catch (Exception ignored) {
        }
        super.onDestroy();
    }

    private void ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT < 26) return;
        try {
            Class<?> chCls = Class.forName("android.app.NotificationChannel");
            Constructor<?> ctor = chCls.getConstructor(String.class, CharSequence.class, int.class);
            // IMPORTANCE_LOW = 2 (silent persistent notification)
            Object ch = ctor.newInstance(CHANNEL_ID, "WiSAC TX Beacon", 2);
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null) {
                Method m = nm.getClass().getMethod("createNotificationChannel", chCls);
                m.invoke(nm, ch);
            }
        } catch (Exception ignored) {
        }
    }

    private Notification buildNotification() {
        Intent openIntent = new Intent(this, MainActivity.class);
        openIntent.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        int piFlags = PendingIntent.FLAG_UPDATE_CURRENT;
        if (Build.VERSION.SDK_INT >= 23) {
            piFlags |= 0x04000000; // PendingIntent.FLAG_IMMUTABLE
        }
        PendingIntent pi = PendingIntent.getActivity(this, 0, openIntent, piFlags);

        String title = txRunning.get()
                ? "WiSAC TX ACTIVE (" + rateHz + " Hz)"
                : "WiSAC Background Ready (:" + HTTP_CONTROL_PORT + ")";
        String text = txRunning.get()
                ? "Illuminating " + targetHost + " • Screen can stay locked"
                : "Waiting for Command Center Start on :" + HTTP_CONTROL_PORT;

        Notification.Builder builder;
        if (Build.VERSION.SDK_INT >= 26) {
            try {
                Constructor<Notification.Builder> c =
                        Notification.Builder.class.getConstructor(Context.class, String.class);
                builder = c.newInstance(this, CHANNEL_ID);
            } catch (Exception e) {
                builder = new Notification.Builder(this);
            }
        } else {
            builder = new Notification.Builder(this);
        }

        builder.setContentTitle(title)
                .setContentText(text)
                .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
                .setOngoing(true)
                .setContentIntent(pi);
        return builder.build();
    }

    private void promoteToForeground(Notification notif) {
        startForeground(NOTIF_ID, notif);
    }

    private void updateNotification() {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null) {
                nm.notify(NOTIF_ID, buildNotification());
            }
        } catch (Exception ignored) {
        }
    }

    public synchronized void startTx() {
        if (txRunning.get()) {
            updateNotification();
            return;
        }
        txRunning.set(true);
        packetsSent.set(0);
        if (wifiLock != null && !wifiLock.isHeld()) wifiLock.acquire();
        if (wakeLock != null && !wakeLock.isHeld()) wakeLock.acquire();
        updateNotification();

        txThread = new Thread(new Runnable() {
            @Override
            public void run() {
                DatagramSocket sock = null;
                try {
                    sock = new DatagramSocket();
                    sock.setBroadcast(true);
                    byte[] payload = "WISAC_PROBE_ANDROID_BG_WISAC_PROBE_".getBytes(StandardCharsets.US_ASCII);
                    InetAddress addr = InetAddress.getByName(targetHost);
                    DatagramPacket pkt = new DatagramPacket(payload, payload.length, addr, UDP_PORT);

                    long nextNs = System.nanoTime();
                    while (txRunning.get()) {
                        sock.send(pkt);
                        packetsSent.incrementAndGet();
                        long periodNs = 1_000_000_000L / Math.max(10, rateHz);
                        nextNs += periodNs;
                        long sleepNs = nextNs - System.nanoTime();
                        if (sleepNs > 500_000L) {
                            Thread.sleep(sleepNs / 1_000_000L, (int) (sleepNs % 1_000_000L));
                        } else if (sleepNs < -50_000_000L) {
                            nextNs = System.nanoTime();
                        }
                    }
                } catch (Exception ignored) {
                } finally {
                    if (sock != null) sock.close();
                    txRunning.set(false);
                    updateNotification();
                }
            }
        }, "WiSAC-BG-TX");
        txThread.start();
    }

    public synchronized void stopTx() {
        txRunning.set(false);
        if (txThread != null) {
            txThread.interrupt();
            txThread = null;
        }
        if (wifiLock != null && wifiLock.isHeld()) wifiLock.release();
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        updateNotification();
    }

    private void startHttpControlServer() {
        httpThread = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    httpServer = new ServerSocket(HTTP_CONTROL_PORT);
                    while (!httpServer.isClosed()) {
                        Socket client = httpServer.accept();
                        handleHttpClient(client);
                    }
                } catch (Exception ignored) {
                }
            }
        }, "WiSAC-BG-HTTP");
        httpThread.setDaemon(true);
        httpThread.start();
    }

    private void handleHttpClient(Socket client) {
        try {
            BufferedReader in = new BufferedReader(new InputStreamReader(client.getInputStream()));
            String reqLine = in.readLine();
            if (reqLine != null) {
                if (reqLine.contains("/start")) {
                    int idx = reqLine.indexOf("rate=");
                    if (idx >= 0) {
                        StringBuilder num = new StringBuilder();
                        for (int i = idx + 5; i < reqLine.length(); i++) {
                            char c = reqLine.charAt(i);
                            if (c >= '0' && c <= '9') num.append(c);
                            else break;
                        }
                        if (num.length() > 0) {
                            try {
                                int parsed = Integer.parseInt(num.toString());
                                if (parsed >= 20 && parsed <= 200) rateHz = parsed;
                            } catch (Exception ignored) {
                            }
                        }
                    }
                    startTx();
                } else if (reqLine.contains("/stop")) {
                    stopTx();
                }
            }
            String json = "{\"running\":" + txRunning.get()
                    + ",\"background\":true"
                    + ",\"rate_hz\":" + rateHz
                    + ",\"target\":\"" + targetHost + "\""
                    + ",\"sent\":" + packetsSent.get() + "}";
            String resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                    + json.length() + "\r\nConnection: close\r\n\r\n" + json;
            OutputStream out = client.getOutputStream();
            out.write(resp.getBytes(StandardCharsets.UTF_8));
            out.flush();
            client.close();
        } catch (Exception ignored) {
        }
    }
}
