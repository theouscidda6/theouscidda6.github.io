const viewer = document.querySelector("dialog");
const enlarged = viewer.querySelector(".enlarged");
const heading = viewer.querySelector("h2");
const caption = viewer.querySelector(".caption");

document.querySelectorAll(".figure").forEach(link => {
  link.addEventListener("click", event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !viewer.showModal) return;
    event.preventDefault();
    enlarged.src = link.href;
    enlarged.alt = link.querySelector("img").alt;
    heading.textContent = link.closest("article").querySelector("h2").textContent;
    caption.textContent = enlarged.alt;
    viewer.showModal();
  });
});

viewer.addEventListener("click", event => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
