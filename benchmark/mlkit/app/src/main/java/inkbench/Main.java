package inkbench;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.view.WindowManager;
import android.widget.TextView;
import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.common.model.DownloadConditions;
import com.google.mlkit.common.model.RemoteModelManager;
import com.google.mlkit.vision.digitalink.common.*;
import com.google.mlkit.vision.digitalink.recognition.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.json.*;

/** Reads files/ink.jsonl, lets ML Kit read every drawing and writes files/answers.jsonl: [key, [[text, score or null], ...], ms]. */
public class Main extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        TextView view = new TextView(this);
        setContentView(view);
        String tag = getIntent().getStringExtra("lang");
        boolean area = getIntent().getBooleanExtra("area", false);
        new Thread(() -> {
            try {
                read(tag == null ? "zh-Hani-CN" : tag, area, view);
            } catch (Exception e) {
                Log.e("inkbench", "FAILED", e);
            }
        }).start();
    }

    private void read(String tag, boolean area, TextView view) throws Exception {
        DigitalInkRecognitionModel model = DigitalInkRecognitionModel.builder(DigitalInkRecognitionModelIdentifier.fromLanguageTag(tag)).build();
        Tasks.await(RemoteModelManager.getInstance().download(model, new DownloadConditions.Builder().build()));
        Log.i("inkbench", "model ready " + tag);
        DigitalInkRecognizer reader = DigitalInkRecognition.getClient(DigitalInkRecognizerOptions.builder(model).setMaxResultCount(50).build());
        int n = 0;
        try (BufferedReader in = new BufferedReader(new InputStreamReader(new FileInputStream(new File(getFilesDir(), "ink.jsonl")), StandardCharsets.UTF_8));
             Writer out = new OutputStreamWriter(new FileOutputStream(new File(getFilesDir(), "answers.jsonl")), StandardCharsets.UTF_8)) {
            for (String line; (line = in.readLine()) != null; ) {
                JSONArray row = new JSONArray(line), strokes = row.getJSONArray(1);
                Ink.Builder ink = Ink.builder();
                float x1 = 1, y1 = 1;
                for (int i = 0; i < strokes.length(); i++) {
                    JSONArray points = strokes.getJSONArray(i);
                    Ink.Stroke.Builder stroke = Ink.Stroke.builder();
                    for (int j = 0; j < points.length(); j++) {
                        float x = (float) points.getJSONArray(j).getDouble(0), y = (float) points.getJSONArray(j).getDouble(1);
                        x1 = Math.max(x1, x);
                        y1 = Math.max(y1, y);
                        stroke.addPoint(Ink.Point.create(x, y));
                    }
                    ink.addStroke(stroke.build());
                }
                long t = System.nanoTime();
                RecognitionResult found;
                if (area) {
                    float side = Math.max(x1, y1);
                    found = Tasks.await(reader.recognize(ink.build(), RecognitionContext.builder().setPreContext("").setWritingArea(new WritingArea(side, side)).build()));
                } else {
                    found = Tasks.await(reader.recognize(ink.build()));
                }
                double ms = (System.nanoTime() - t) / 1e6;
                JSONArray list = new JSONArray();
                for (RecognitionCandidate c : found.getCandidates())
                    list.put(new JSONArray().put(c.getText()).put(c.getScore() == null ? JSONObject.NULL : (double) c.getScore()));
                out.write(new JSONArray().put(row.get(0)).put(list).put(Math.round(ms * 10) / 10.0) + "\n");
                if (++n % 200 == 0) {
                    out.flush();
                    int now = n;
                    runOnUiThread(() -> view.setText(tag + " " + now));
                    Log.i("inkbench", "read " + n);
                }
            }
        }
        Log.i("inkbench", "DONE " + n);
        runOnUiThread(() -> view.setText("done"));
    }
}
