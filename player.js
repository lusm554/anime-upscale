// All five views share one 1920×1920 video frame and one audio clock.
// Draw both from the same decoded frame, including while paused or seeking.
(() => {
  const player = document.querySelector('#video');
  const video = player.querySelector('video');
  const viewport = player.querySelector('#viewport');
  const back = viewport.querySelector('.back').getContext('2d', {alpha: false});
  const front = viewport.querySelector('.front').getContext('2d', {alpha: false});
  const split = player.querySelector('#split');
  const seek = player.querySelector('#seek');
  const play = player.querySelector('#play');
  const sound = player.querySelector('#sound');
  const time = player.querySelector('output');
  const screen = player.querySelector('#screen');
  const error = player.querySelector('[role=alert]');
  const left = player.querySelector('#left');
  const right = player.querySelector('#right');
  const crops = {
    jan: [0, 0, 960, 720],
    apisr: [960, 0, 960, 720],
    ai: [0, 720, 960, 720],
    lanczos: [960, 720, 960, 720],
    orig: [0, 1440, 640, 480],
  };
  let pair = [left.value, right.value];
  function choose(side) {
    if (left.value === right.value) {
      if (side === left) right.value = pair[0];
      else left.value = pair[1];
    }
    pair = [left.value, right.value];
    viewport.setAttribute('aria-label', 'Слева ' + left.selectedOptions[0].text +
        ', справа ' + right.selectedOptions[0].text);
    draw();
  }
  left.onchange = right.onchange = event => choose(event.target);
  player.querySelector('#swap').onclick = () => {
    [left.value, right.value] = [right.value, left.value];
    choose();
  };
  const preview = new Image();
  preview.onload = draw;
  preview.src = 'media/preview.jpg?v=6';

  function draw() {
    const source = video.readyState >= 2 ? video : preview;
    if (source === preview && !preview.naturalWidth) return;
    back.drawImage(source, ...crops[right.value], 0, 0, 960, 720);
    front.drawImage(source, ...crops[left.value], 0, 0, 960, 720);
  }

  function frame() {
    draw();
    video.requestVideoFrameCallback(frame);
  }
  if (video.requestVideoFrameCallback) {
    video.requestVideoFrameCallback(frame);
  } else {
    const tick = () => {
      draw();
      if (!video.paused) requestAnimationFrame(tick);
    };
    video.addEventListener('play', tick);
  }
  for (const event of ['loadeddata', 'seeked', 'pause']) {
    video.addEventListener(event, draw);
  }

  // The compositor moves the wipe. Only video frames and source changes
  // update the two canvases, even while dragging on a paused frame.
  let pending = 0;
  let bounds;
  function updateSplit() {
    if (pending) return;
    pending = requestAnimationFrame(() => {
      pending = 0;
      viewport.style.setProperty('--x', split.value + '%');
    });
  }
  split.oninput = updateSplit;
  function drag(event) {
    split.valueAsNumber = (event.clientX - bounds.left) * 100 / bounds.width;
    updateSplit();
  }
  viewport.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    bounds = viewport.getBoundingClientRect();
    viewport.setPointerCapture(event.pointerId);
    drag(event);
  };
  viewport.onpointermove = event => {
    if (viewport.hasPointerCapture(event.pointerId)) drag(event);
  };
  viewport.onpointerup = event => {
    if (viewport.hasPointerCapture(event.pointerId)) drag(event);
  };

  function clock(seconds) {
    return Math.floor(seconds / 60) + ':' +
        String(Math.floor(seconds % 60)).padStart(2, '0');
  }
  video.onloadedmetadata = () => {
    seek.max = video.duration;
    seek.disabled = false;
  };
  video.ontimeupdate = () => {
    seek.value = video.currentTime;
    time.textContent = clock(video.currentTime) + ' / ' + clock(Math.round(video.duration));
  };
  seek.oninput = () => { video.currentTime = Number(seek.value); };
  video.onplay = () => { play.textContent = 'Пауза'; };
  video.onpause = () => { play.textContent = video.ended ? 'Повторить' : 'Смотреть'; };
  video.onwaiting = () => { play.textContent = 'Загрузка…'; };
  video.onplaying = video.onplay;
  video.onerror = () => {
    error.textContent = 'Видео не загрузилось. Обновите страницу или откройте её в другом браузере.';
  };
  play.onclick = async () => {
    if (!video.paused) return video.pause();
    try {
      if (audio) audio.resume();
      await video.play();
    } catch (reason) {
      if (reason.name !== 'AbortError') video.onerror();
    }
  };
  const volume = player.querySelector('#volume');
  const level = player.querySelector('#level');
  let lastVolume = 15;
  let audio;
  let gain;
  video.volume = 0.15;
  // Some mobile browsers leave media volume under system control.
  if (video.volume > 0.16 && window.AudioContext) {
    audio = new AudioContext();
    gain = audio.createGain();
    audio.createMediaElementSource(video).connect(gain).connect(audio.destination);
  }
  function setVolume(value) {
    if (value) lastVolume = value;
    volume.value = value;
    if (gain) gain.gain.value = value / 100;
    else video.volume = value / 100;
    video.muted = value === 0;
    level.textContent = value + '%';
    sound.textContent = value ? 'Звук' : 'Без звука';
    sound.setAttribute('aria-pressed', String(!value));
    sound.setAttribute('aria-label', value ? 'Выключить звук' : 'Включить звук');
  }
  volume.oninput = () => setVolume(Number(volume.value));
  sound.onclick = () => setVolume(video.muted ? lastVolume : 0);
  setVolume(15);
  screen.hidden = !document.fullscreenEnabled;
  screen.onclick = () => document.fullscreenElement ?
      document.exitFullscreen() : player.requestFullscreen();
  document.onfullscreenchange = () => {
    screen.textContent = document.fullscreenElement ? 'Свернуть' : 'На весь экран';
  };
  video.src = 'media/compare.mp4?v=6';
})();
