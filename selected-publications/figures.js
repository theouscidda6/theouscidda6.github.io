const viewer = document.querySelector("dialog");
const plate = viewer.querySelector(".plate");
const heading = viewer.querySelector("h2");
const caption = viewer.querySelector(".caption");

document.querySelectorAll(".figure").forEach(link => {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !viewer.showModal) return;
    event.preventDefault();
    const thumbnail = link.querySelector("img");
    const enlarged = new Image(Number(link.dataset.width), Number(link.dataset.height));
    enlarged.className = "enlarged";
    enlarged.alt = thumbnail.alt;
    enlarged.addEventListener("load", () => enlarged.classList.add("ready"), { once: true });
    viewer.style.setProperty("--figure-ratio", enlarged.width / enlarged.height);
    plate.style.backgroundImage = `url("${thumbnail.src}")`;
    plate.replaceChildren(enlarged);
    enlarged.src = link.href;
    heading.textContent = link.closest("article").querySelector("h2").textContent;
    caption.textContent = link.dataset.caption;
    viewer.showModal();
  });
});

viewer.addEventListener("click", event => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
