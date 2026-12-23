"use strict";

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const setIcon = (button, name) => button.querySelector("use").setAttribute("href", "#" + name);

for (const row of $$("[data-resource]")) {
  const key = row.dataset.resource;
  const url = huggingFace[key].trim();
  if (!/^https:\/\/huggingface\.co\/[^\s]+$/.test(url)) continue;
  row.href = url;
  row.removeAttribute("aria-disabled");
  row.querySelector("b").textContent = key === "dataset" ? "View dataset" : "View weights";
  const link = document.querySelector('[data-hf="' + key + '"]');
  link.href = url;
  link.querySelector("small").remove();
}

const menu = $(".menu");
const nav = $("#navigation");
function showMenu(open) {
  menu.setAttribute("aria-expanded", open);
  nav.classList.toggle("open", open);
  setIcon(menu, open ? "close" : "menu");
}
menu.onclick = () => showMenu(!nav.classList.contains("open"));
document.addEventListener("click", event => {
  if (!menu.contains(event.target) && nav.classList.contains("open")) showMenu(false);
});

const sections = $$("main > section");
const links = $$("nav a");
function setNavigation() {
  const active = sections.filter(section => section.getBoundingClientRect().top <= 125).pop() || sections[0];
  for (const a of links) {
    if (a.hash === "#" + active.id) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  }
}
addEventListener("scroll", setNavigation, {passive:true});
addEventListener("resize", setNavigation);
setNavigation();

const motion = $("#motion");
const motionButton = $("#motion-play");
function reflectMotion() {
  setIcon(motionButton, motion.paused ? "play" : "pause");
  motionButton.title = (motion.paused ? "Play" : "Pause") + " motion preview";
  motionButton.setAttribute("aria-label", motionButton.title);
}
function toggleMotion() {
  if (!motion.paused) return motion.pause();
  if (motion.error) motion.load();
  motion.play().catch(reflectMotion);
}
motion.addEventListener("play", reflectMotion);
motion.addEventListener("pause", reflectMotion);
motion.onclick = motionButton.onclick = toggleMotion;
motion.muted = true;
if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
  motion.autoplay = false;
  motion.pause();
} else motion.play().catch(reflectMotion);
reflectMotion();

const recording = $("#recording");
const player = $("#player");
const views = $("#views");
const panels = $$(".panel");
const contexts = panels.map(panel => panel.querySelector("canvas").getContext("2d"));
const seek = $("#seek");
const speed = $("#speed");
const timer = $("#clock");
const error = $("#media-error");

const toggle = $("#toggle");
function reflectState() {
  setIcon(toggle, recording.paused ? "play" : "pause");
  toggle.title = (recording.paused ? "Play" : "Pause") + " recording";
  toggle.setAttribute("aria-label", toggle.title);
}
for (const event of ["play", "pause", "emptied"]) recording.addEventListener(event, reflectState);
toggle.onclick = () => {
  if (!recording.paused) return recording.pause();
  recording.play().catch(e => {if (e.name !== "AbortError") error.hidden = false});
};
reflectState();

// All four tiles come from a single video frame, including after a seek.
function paint(source) {
  for (const [index, context] of contexts.entries()) {
    context.drawImage(source, index % 2 * 576, index > 1 ? 384 : 0, 576, 384, 0, 0, 576, 384);
  }
}
function timeLabel(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}
function showTime(time) {
  const duration = Number(seek.max);
  timer.textContent = timeLabel(time) + " / " + timeLabel(Math.round(duration));
  seek.value = time;
  seek.style.setProperty("--played", 100 * time / duration + "%");
  seek.setAttribute("aria-valuetext", time.toFixed(2) + " seconds of " + duration.toFixed(2));
}
function drawFrame() {
  if (recording.readyState < 2 || recording.seeking) return;
  paint(recording);
  showTime(recording.currentTime);
}
let callback;
function drawWhilePlaying() {
  drawFrame();
  if (recording.paused) return;
  if (recording.requestVideoFrameCallback) callback = recording.requestVideoFrameCallback(drawWhilePlaying);
  else callback = requestAnimationFrame(drawWhilePlaying);
}
function stopDrawing() {
  if (callback === undefined) return;
  if (recording.cancelVideoFrameCallback) recording.cancelVideoFrameCallback(callback);
  else cancelAnimationFrame(callback);
}
recording.addEventListener("playing", () => {stopDrawing(); drawWhilePlaying()});
recording.addEventListener("pause", () => {stopDrawing(); drawFrame()});
recording.addEventListener("seeked", drawFrame);
recording.addEventListener("error", () => {error.hidden = false});

// Title, caption, frames, seconds, and optional Interact sequence ID.
// The four linked excerpts use source frames 78–174, 22–82, 29–81 and 19–96
// (inclusive). Their event views are reflected horizontally to match RGB.
const revision = "fb77a93eef1135a2cd2e3482bde59291c23145a9";
const examples = [
  ["Pour a drink", "Tilt the bottle with one hand and steady the cup with the other.", 97, 6.499393, "20260908_200335"],
  ["Hidden object", "Retrieve an object from behind a box.", 91, 6.0974],
  ["Open a bottle", "Hold the bottle steady and twist off the cap.", 61, 4.087247, "20260907_185410"],
  ["Overlapping cups", "Find the target among overlapping containers.", 181, 12.1277],
  ["Retrieve a cup", "Take a cup from behind an obstacle.", 116, 7.7725],
  ["Swap cups", "Switch the two cups between hands.", 53, 3.551215, "20260909_144555"],
  ["Reach behind", "Reach behind a box to retrieve a small object.", 136, 9.1126],
  ["Wipe the table", "Wipe the tabletop in a circular motion.", 78, 5.226315, "20260910_114019"],
  ["Reach around", "Reach around an obstacle to pick up a cup.", 90, 6.0304],
  ["Fold a towel", "Fold a towel on the tabletop.", 153, 10.2516]
];
function file(index, extension) {
  const sequence = examples[index][4];
  const suffix = sequence ? "?v=" + sequence : "";
  return "clip-" + String(index + 1).padStart(2, "0") + "." + extension + suffix;
}
let activeClip = 0;
let pendingSeek = null;
function choose(index, play) {
  recording.pause();
  stopDrawing();
  activeClip = index;
  pendingSeek = null;
  error.hidden = true;
  const sequence = examples[index][4];
  const source = $("#source-recording");
  source.hidden = !sequence;
  if (sequence) {
    source.href = huggingFace.dataset + "/blob/" + revision + "/Interact/RGB/" + sequence + ".mp4";
    source.title = "Interact · " + sequence;
  } else source.removeAttribute("href");
  $("#current").textContent = examples[index][1];
  for (const item of $$(".clip")) item.setAttribute("aria-pressed", Number(item.dataset.index) === index);
  recording.setAttribute("aria-label", examples[index][1]);
  recording.poster = file(index, "webp");
  recording.src = file(index, "mp4");
  error.querySelector("a").href = recording.src;
  recording.defaultPlaybackRate = Number(speed.value);
  recording.load();
  recording.playbackRate = Number(speed.value);
  seek.max = examples[index][3];
  showTime(0);
  // play() clears the paused flag before the first frame arrives.
  // Use the selected thumbnail while the new video buffers.
  const poster = $("#clips [aria-pressed=true] img");
  function showPoster() {
    if (activeClip === index && !recording.currentTime && (recording.paused || recording.readyState < 2)) paint(poster);
  }
  if (poster.naturalWidth) showPoster();
  else {
    for (const ctx of contexts) ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    poster.addEventListener("load", showPoster, {once:true});
  }
  if (play) $("#toggle").click();
}
function group(which, play) {
  for (const button of $$("#groups button")) button.setAttribute("aria-pressed", Number(button.dataset.group) === which);
  const clips = $("#clips");
  clips.replaceChildren();
  for (let i = which * 5; i < which * 5 + 5; i++) {
    const button = document.createElement("button");
    button.className = "clip";
    button.type = "button";
    button.dataset.index = i;
    const thumb = document.createElement("span");
    thumb.className = "thumb";
    const img = new Image();
    img.alt = "";
    img.src = file(i, "webp");
    thumb.append(img);
    button.append(thumb, examples[i][0]);
    button.onclick = () => {
      if (activeClip !== i) choose(i, true);
      else $("#toggle").click();
    };
    clips.append(button);
  }
  choose(which * 5, play);
}
for (const button of $$("#groups button")) button.onclick = () => {
  if (button.getAttribute("aria-pressed") === "false") group(Number(button.dataset.group), true);
};
recording.addEventListener("loadedmetadata", () => {
  seek.max = recording.duration;
  recording.playbackRate = Number(speed.value);
  if (pendingSeek !== null) {
    recording.currentTime = pendingSeek;
    pendingSeek = null;
  }
});
function seekTo(target) {
  target = Math.max(0, Math.min(Number(seek.max) - .002, target));
  if (recording.readyState === 0) {
    pendingSeek = target;
    if (recording.networkState !== 2) {
      recording.preload = "auto";
      recording.load();
    }
  } else recording.currentTime = target;
  showTime(target);
}
seek.oninput = () => seekTo(Number(seek.value));
function step(direction) {
  recording.pause();
  const dt = Number(seek.max) / examples[activeClip][2];
  const current = Math.floor((pendingSeek ?? recording.currentTime) / dt + .001);
  seekTo((Math.max(0, current + direction) + .25) * dt);
}
$("#next-frame").onclick = () => step(1);
$("#prev-frame").onclick = () => step(-1);
speed.onchange = () => {recording.playbackRate = Number(speed.value)};

const full = $("#enlarge");
function updateSize() {
  const big = document.fullscreenElement === player || player.classList.contains("theater");
  full.setAttribute("aria-label", big ? "Exit full screen" : "Enter full screen");
  setIcon(full, big ? "shrink" : "expand");
}
document.addEventListener("fullscreenchange", updateSize);
full.onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (player.classList.contains("theater")) player.classList.remove("theater");
  else {
    try {await player.requestFullscreen()}
    catch {player.classList.add("theater")}
  }
  updateSize();
};
document.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  if (nav.classList.contains("open")) {showMenu(false);menu.focus()}
  else if (player.classList.contains("theater")) full.click();
});

if (contexts.every(Boolean)) {
  player.classList.add("ready");
  recording.controls = false;
  views.hidden = $(".controls").hidden = $(".example").hidden = false;
  group(0, false);
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(([item]) => {
      if (!item.isIntersecting && recording.currentTime > 0 && !player.classList.contains("theater")) recording.pause();
    });
    observer.observe(player);
  }
}

// Paper, Table 2. Rows within each subset are RGB only and RGB + events.
const results = [[41.79,38.68,23.40,20.97],[25.54,22.72,14.53,13.57]];
const definitions = [
  "MPJPE is the mean per-joint position error.",
  "PA-MPJPE measures joint error after a single similarity alignment of the full pose in each frame."
];
for (const button of $$("#metrics button")) button.onclick = () => {
  const i = Number(button.dataset.metric);
  for (const b of $$("#metrics button")) b.setAttribute("aria-pressed", b === button);
  $$(".bar").forEach((bar,index) => {
    const value = results[i][index];
    bar.querySelector("strong").textContent = value.toFixed(2) + " mm";
    bar.querySelector("i").style.width = value / (i ? 30 : 45) * 100 + "%";
  });
  $("#definition").textContent = definitions[i];
};

let resetCopy;
$("#copy").onclick = async () => {
  const code = $("#bib");
  const label = $("#copy span");
  try {
    await navigator.clipboard.writeText(code.textContent);
    label.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent = "Text selected";
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => {label.textContent = "Copy BibTeX"}, 2200);
};
