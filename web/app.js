const data = window.PRICING;

function showTable() {
  const rows = document.getElementById("rows");
  for (const day of data.predictions) {
    const row = rows.insertRow();
    row.insertCell().textContent = day.date;
    row.insertCell().textContent = "₹" + day.forecast_cost.toFixed(2);
    row.insertCell().textContent = Math.round(day.markup_percent) + "%";
    row.insertCell().textContent = "₹" + day.price_per_kg.toFixed(2);
  }
}

function getMonths() {
  const months = {};
  for (const day of data.history) {
    const name = day.date.slice(0, 7);
    if (!months[name]) {
      months[name] = { name: name, cost: 0, price: 0, days: 0 };
    }
    months[name].cost += day.cost;
    months[name].price += day.price;
    months[name].days += 1;
  }
  return Object.values(months).map((month) => ({
    name: month.name,
    cost: month.cost / month.days,
    price: month.price / month.days,
  }));
}

function drawChart(months, count) {
  const highest = Math.max(...months.map((month) => month.price));
  let costPoints = "";
  let pricePoints = "";
  for (let i = 0; i < count; i++) {
    const x = 10 + (i * 580) / (months.length - 1);
    costPoints += x + "," + (210 - (months[i].cost / highest) * 200) + " ";
    pricePoints += x + "," + (210 - (months[i].price / highest) * 200) + " ";
  }
  document.getElementById("chart").innerHTML =
    `<polyline points="${costPoints}" stroke="blue" /><polyline points="${pricePoints}" stroke="red" />`;

  const month = months[count - 1];
  document.getElementById("month").textContent =
    month.name + ": cost ₹" + month.cost.toFixed(2) + ", our price ₹" + month.price.toFixed(2);
}

if (data) {
  document.getElementById("message").textContent =
    "Cost at " + data.market + " market on " + data.latest_date + ": ₹" + data.latest_cost.toFixed(2);
  showTable();

  const months = getMonths();
  drawChart(months, months.length);

  const play = document.getElementById("play");
  play.onclick = function () {
    let count = 1;
    play.disabled = true;
    const timer = setInterval(function () {
      drawChart(months, count);
      if (count === months.length) {
        clearInterval(timer);
        play.disabled = false;
      }
      count++;
    }, 400);
  };
}