"use strict";
document.querySelectorAll(".comparison input[type=range]").forEach((input) => {
  const update = () => {
    input.closest(".comparison").style.setProperty("--position", `${input.value}%`);
    input.setAttribute("aria-valuetext", `${input.value}% before, ${100 - input.value}% after`);
  };
  input.addEventListener("input", update);
  update();
});
document.querySelectorAll(".filter").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".filter").forEach((other) => {
      const active = other === button;
      other.classList.toggle("active", active);
      other.setAttribute("aria-pressed", String(active));
    });
    const group = button.dataset.group;
    document.querySelectorAll(".result-card").forEach((card) => {
      card.hidden = group !== "all" && card.dataset.group !== group;
    });
    const count = document.querySelectorAll(".result-card:not([hidden])").length;
    document.getElementById("gallery-status").textContent = `${count} photographs shown`;
  });
});
