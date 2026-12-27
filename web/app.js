const dateInput = document.getElementById("date");
const startButton = document.getElementById("start");
const skipButtons = document.querySelectorAll(".skip");
const message = document.getElementById("message");
const rows = document.getElementById("rows");

let days = [];

async function request(path, body) {
  const options = body ? { method: "POST", body: JSON.stringify(body) } : {};
  const response = await fetch(path, options);
  const content = await response.json();
  if (!response.ok) {
    throw new Error(content.error);
  }
  return content;
}

function addRow(day) {
  const row = rows.insertRow(0);
  row.insertCell().textContent = day.date;
  row.insertCell().textContent = "₹" + day.cost.toFixed(2);
  row.insertCell().textContent = Math.round(day.markup_percent) + "%";
  row.insertCell().textContent = "₹" + day.price.toFixed(2);
}

function drawChart() {
  const highest = Math.max(...days.map((day) => day.price));
  const step = 580 / Math.max(days.length - 1, 1);
  const getPoints = (name) =>
    days.map((day, i) => 10 + i * step + "," + (210 - (day[name] / highest) * 200)).join(" ");

  document.getElementById("chart").innerHTML =
    `<polyline points="${getPoints("cost")}" stroke="blue" /><polyline points="${getPoints("price")}" stroke="red" />`;
  document.getElementById("month").textContent = days[0].date + " to " + days[days.length - 1].date;
}

function describeDay(day) {
  const total = "Learnt from " + day.days_learned + " real days so far.";
  const sales = day.finished && day.finished.sales;
  if (!sales) {
    return total;
  }
  return (
    "The day before, the model expected " + sales.expected_kg.toFixed(1) +
    " kg to sell and the shop sold " + sales.real_kg.toFixed(1) + " kg. " + total
  );
}

function showDay(day) {
  days.push(day);
  addRow(day);
  drawChart();
  message.textContent = describeDay(day);
}

function isFinished() {
  return days.length === 0 || days[days.length - 1].is_last;
}

function setButtons(isBusy) {
  startButton.disabled = isBusy;
  skipButtons.forEach((button) => {
    button.disabled = isBusy || isFinished();
  });
}

async function run(action) {
  setButtons(true);
  try {
    await action();
  } catch (error) {
    message.textContent = error.message;
  }
  setButtons(false);
}

async function start() {
  const day = await request("/start", { date: dateInput.value });
  days = [];
  rows.innerHTML = "";
  showDay(day);
}

async function skip(count) {
  for (let i = 0; i < count && !isFinished(); i++) {
    showDay(await request("/next", {}));
  }
}

startButton.onclick = () => run(start);
skipButtons.forEach((button) => {
  button.onclick = () => run(() => skip(Number(button.value)));
});

request("/settings").then((settings) => {
  dateInput.min = settings.first;
  dateInput.max = settings.last;
  dateInput.value = settings.default;
});