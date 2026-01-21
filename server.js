const express = require("express");
const tf = require("@tensorflow/tfjs");
const bodyParser = require("body-parser");
const fs = require("fs");
const csv = require("csv-parser");

const app = express();
app.use(bodyParser.json());

let model;

async function loadDataFromCSV(filePath) {
  const inputs = [];
  const labels = [];

  return new Promise((resolve, reject) => {
    fs.createReadStream(filePath)
      .pipe(csv())
      .on("data", (row) => {
        const ex = parseFloat(row.exclamationMarks);
        const promo = parseFloat(row.promoWords);
        const spam = parseFloat(row.isSpam);

        if (!isNaN(ex) && !isNaN(promo) && !isNaN(spam)) {
          inputs.push([ex, promo]);
          labels.push([spam]);
        }
      })
      .on("end", () => {
        console.log(`📊 Завантажено рядків: ${inputs.length}`);
        resolve({
          xs: tf.tensor2d(inputs),
          ys: tf.tensor2d(labels),
        });
      })
      .on("error", reject);
  });
}

async function setupAI() {
  try {
    const { xs, ys } = await loadDataFromCSV("./data.csv");

    model = tf.sequential();
    model.add(
      tf.layers.dense({ units: 8, activation: "relu", inputShape: [2] }),
    );
    model.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));

    // Зменшуємо швидкість навчання (optimizer), щоб уникнути NaN
    model.compile({
      optimizer: tf.train.adam(0.01),
      loss: "binaryCrossentropy",
    });

    console.log("⏳ Навчання моделі...");
    await model.fit(xs, ys, { epochs: 200, verbose: 0 });

    // Очищуємо пам'ять від тренувальних тензорів
    xs.dispose();
    ys.dispose();

    console.log("AI Модель готова!");
  } catch (err) {
    console.error("Помилка ініціалізації AI:", err.message);
  }
}

app.post("/check", (req, res) => {
  try {
    // Явно перетворюємо вхідні дані на числа
    const ex = Number(req.body.exclamationMarks);
    const promo = Number(req.body.promoWords);

    if (isNaN(ex) || isNaN(promo)) {
      return res.status(400).json({ error: "Некоректні вхідні дані" });
    }

    // Робимо прогноз в блоці tidy для очищення пам'яти
    const result = tf.tidy(() => {
      const input = tf.tensor2d([[ex, promo]]);
      return model.predict(input);
    });

    const score = result.dataSync()[0];
    result.dispose(); // Видаляємо тензор результату

    const probability = (score * 100).toFixed(2);

    res.json({
      probability: `${probability}%`,
      type: score > 0.5 ? "SPAM" : "NOT SPAM",
      status: score > 0.5 ? "Підозріло" : "Ок",
    });
  } catch (error) {
    res.status(500).json({ error: "Помилка при аналізі" });
  }
});

const PORT = 4000;
setupAI().then(() => {
  app.listen(PORT, () => console.log(`Сервер: http://localhost:${PORT}`));
});
