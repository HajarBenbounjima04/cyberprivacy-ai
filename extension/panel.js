const $ = (id) => document.getElementById(id);
let excluded = [], added = [], masked = "", allowed = false, version = 0;

function invalidate(message = "") {
  version++;
  masked = ""; allowed = false;
  $("result").hidden = true;
  $("reviewed").checked = false;
  $("copy").disabled = true;
  $("status").textContent = message;
}

async function analyze() {
  invalidate("Analyse en cours…");
  const current = version;
  try {
    const response = await fetch("http://127.0.0.1:8000/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Token": $("token").value.trim() },
      body: JSON.stringify({ text: $("text").value, excluded, added }),
    });
    const data = await response.json();
    if (current !== version) return; // le texte a changé entre-temps
    if (!response.ok) {
      $("status").textContent = typeof data.detail === "string" ? data.detail : "Requête refusée.";
      return;
    }
    render(data);
  } catch {
    if (current === version) $("status").textContent = "API locale injoignable : lancez python api.py.";
  }
}

function render(data) {
  masked = data.masked_text; allowed = data.allowed;
  $("masked").textContent = masked;
  $("status").textContent = allowed
    ? `${data.entities.length} donnée(s) détectée(s). Relisez avant de copier.`
    : "Résidu détecté : copie bloquée.";
  $("entities").replaceChildren(...data.entities.map((e) => {
    const row = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = e.locked || !excluded.includes(e.text);
    box.disabled = e.locked;
    box.onchange = () => {
      excluded = box.checked ? excluded.filter((t) => t !== e.text) : [...excluded, e.text];
      analyze();
    };
    row.append(box, `${e.label} : ${e.text}`);
    return row;
  }));
  if (!$("label").options.length) $("label").append(...data.labels.map((l) => new Option(l)));
  $("result").hidden = false;
}

$("analyze").onclick = analyze;
$("text").oninput = () => { excluded = []; added = []; invalidate(); };
$("add").onclick = () => {
  const value = $("value").value.trim();
  if (!value) return;
  if (!$("text").value.includes(value)) { $("status").textContent = "Texte à ajouter introuvable."; return; }
  added.push({ value, label: $("label").value });
  excluded = excluded.filter((t) => t !== value);
  $("value").value = "";
  analyze();
};
$("reviewed").onchange = () => { $("copy").disabled = !($("reviewed").checked && allowed); };
$("copy").onclick = async () => {
  await navigator.clipboard.writeText(masked);
  $("status").textContent = "Copié. Collez-le dans votre assistant.";
};
