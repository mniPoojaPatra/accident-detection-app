// static/scripts.js

// helper: show a short lived success message for non-accident
function showNonAccident(text) {
  const el = document.getElementById('nonAccidentBox');
  if (!el) {
    // create on the fly if not present
    const box = document.createElement('div');
    box.id = 'nonAccidentBox';
    box.style.background = '#e8f8ef'; // very light green
    box.style.border = '1px solid #b7e8c9';
    box.style.color = '#0a6b2b';
    box.style.padding = '10px';
    box.style.marginTop = '12px';
    box.style.borderRadius = '6px';
    box.style.fontWeight = '600';
    box.innerText = text;
    const container = document.querySelector('.container') || document.body;
    container.insertBefore(box, container.firstChild);
    setTimeout(() => { box.remove(); }, 4500);
    return;
  }
  el.innerText = text;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 4500);
}

async function uploadImage(){
  try {
    const f = document.getElementById('imgfile').files[0];
    if(!f){ alert('Pick an image'); return; }
    const fd = new FormData(); fd.append('file', f);
    const res = await fetch('/predict-image', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(()=>({error:'Server error'}));
      document.getElementById('imgResult').innerText = 'Error: ' + (err.error || res.statusText);
      return;
    }
    const data = await res.json();
    document.getElementById('imgResult').innerText = `Label: ${data.label} (score: ${data.score.toFixed(2)})`;
    if(data.label === 'Accident') {
      showAlert(`Accident predicted in image (score ${data.score.toFixed(2)})`);
    } else {
      hideAlert();
      showNonAccident(`No accident predicted (confidence ${data.score.toFixed(2)})`);
    }
  } catch (e) {
    document.getElementById('imgResult').innerText = 'Error: ' + e.message;
  }
}

async function uploadVideo(){
  try {
    const f = document.getElementById('vidfile').files[0];
    if(!f){ alert('Pick a video'); return; }
    const fd = new FormData(); fd.append('file', f);
    const res = await fetch('/predict-video', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(()=>({error:'Server error'}));
      document.getElementById('vidResult').innerText = 'Error: ' + (err.error || res.statusText);
      return;
    }
    const data = await res.json();
    document.getElementById('vidResult').innerText = `Label: ${data.label} (score: ${data.score.toFixed(2)}), frames_checked: ${data.frames_checked}`;
    if(data.label === 'Accident') {
      showAlert(`Accident predicted in video (score ${data.score.toFixed(2)})`);
    } else {
      hideAlert();
      showNonAccident(`No accident predicted in video (confidence ${data.score.toFixed(2)})`);
    }
  } catch (e) {
    document.getElementById('vidResult').innerText = 'Error: ' + e.message;
  }
}

function showAlert(text){
  document.getElementById('alertText').innerText = text;
  document.getElementById('alertBox').classList.remove('hidden');
}

function hideAlert(){
  document.getElementById('alertBox').classList.add('hidden');
}

async function sendAlert() {
  const to = prompt("Enter receiver email:");
  if (!to) {
    alert("Email is required");
    return;
  }

  const bodyText = document.getElementById("alertText").innerText;

  try {
    const res = await fetch("/send-alert", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        to_email: to,              // ✅ REQUIRED
        subject: "Accident Alert",
        body: bodyText
      })
    });

    const data = await res.json();

    if (data.sent) {
      alert("Alert sent successfully");
    } else {
      alert("Failed to send: " + (data.error || "Unknown error"));
    }
  } catch (e) {
    alert("Failed to send alert: " + e.message);
  }
}


