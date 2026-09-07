// Index bookkeeping for HTMX-driven repeating form rows (strategy builder).
//
// nextIndex() reads a `data-next-index` counter off the row container and
// always increments it -- never derives the next index from the current
// child count, since row removal (removeRow, pure client-side, no server
// round-trip) can leave gaps that would make a length-based count collide
// with an existing row's index. See web/forms.py's nest_form() for how
// gapped indices on the way back in are handled.
function nextIndex(containerId) {
  const el = document.getElementById(containerId);
  const current = parseInt(el.dataset.nextIndex || "0", 10);
  el.dataset.nextIndex = String(current + 1);
  return current;
}

function removeRow(button) {
  const row = button.closest(".repeat-row");
  if (row) row.remove();
}
