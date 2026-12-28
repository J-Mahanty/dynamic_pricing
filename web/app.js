const data = window.PRICING;

const dateInput = document.getElementById("date");
const startButton = document.getElementById("start");
const skipButtons = document.querySelectorAll(".skip");
const message = document.getElementById("message");
const rows = document.getElementById("rows");

let first = 0;
let current = 0;

function addRow(day) {
  const row = rows.insertRow(0);
  row.insertCell().textContent = day.date;
  row.insertCell().textContent = "₹" + day.cost.toFixed(2);
  row.insertCell().textContent = Math.round(day.markup_percent) + "%";
  row.insertCell().textContent = "₹" + day.price.toFixed(2);
}

function drawChart() {
  const days = data.days.slice(first, current + 1);
  const highest = Math.max(...days.map((day) => day.price));
  const step = 580 / Math.max(days.length - 1, 1);
  const getPoints = (name) =>
    days.map((day, i) => 10 + i * step + "," + (210 - (day[name] / highest) * 200)).join(" ");

  document.getElementById("chart").innerHTML =
    `<polyline points="${getPoints("cost")}" stroke="blue" /><polyline points="${getPoints("price")}" stroke="red" />`;
  document.getElementById("month").textContent = days[0].date + " to " + days[days.length - 1].date;
}

function showMessage() {
  const total = "Learnt from " + data.days[current].days_learnt + " real days so far.";
  const sales = current > first && data.days[current - 1].sales;
  message.textContent = sales
    ? "The day before, the model expected " + sales.expected_kg.toFixed(1) +
      " kg to sell and the shop sold " + sales.kg_sold.toFixed(1) + " kg. " + total
    : total;
}

function update() {
  drawChart();
  showMessage();
  skipButtons.forEach((button) => {
    button.disabled = current === data.days.length - 1;
  });
}

function start() {
  const chosen = data.days.findIndex((day) => day.date === dateInput.value);
  if (chosen === -1) {
    message.textContent = "Choose a date from " + dateInput.min + " to " + dateInput.max;
    return;
  }
  first = chosen;
  current = chosen;
  rows.innerHTML = "";
  addRow(data.days[current]);
  update();
}

function skip(count) {
  const last = Math.min(current + count, data.days.length - 1);
  while (current < last) {
    current++;
    addRow(data.days[current]);
  }
  update();
}

if (data && data.days) {
  dateInput.min = data.days[0].date;
  dateInput.max = data.days[data.days.length - 1].date;
  dateInput.value = dateInput.min;
  startButton.onclick = start;
  skipButtons.forEach((button) => {
    button.onclick = () => skip(Number(button.value));
  });
} else {
  startButton.disabled = true;
  message.textContent = "No prices yet. Run python src/pricing.py --web";
}