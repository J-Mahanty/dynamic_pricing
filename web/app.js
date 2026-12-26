const data = window.PRICING;

const rupees = (value) => "₹" + value.toFixed(2);

const showDate = (text) =>
  new Date(text + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" });

if (data) {
  const next = data.predictions[0];
  document.getElementById("market").textContent =
    `Potatoes cost ${rupees(data.latest_cost)} per kg at the ${data.market} market on ${showDate(data.latest_date)}.`;
  document.getElementById("next-date").textContent = `On ${showDate(next.date)}, charge`;
  document.getElementById("next-price").textContent = rupees(next.price_per_kg);

  data.predictions.forEach((day) => {
    const row = document.getElementById("rows").insertRow();
    [
      showDate(day.date),
      rupees(day.forecast_cost),
      `${Math.round(day.markup_percent)}%`,
      rupees(day.price_per_kg),
    ].forEach((text) => {
      row.insertCell().textContent = text;
    });
  });

  document.getElementById("content").hidden = false;
}