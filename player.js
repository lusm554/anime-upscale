// Each encoded frame holds the original above the neural version.
// Draw both from the same decoded frame, including while paused or seeking.
(() => {
  const player = document.querySelector('#video');
  const video = player.querySelector('video');
  const canvas = player.querySelector('canvas');
  const context = canvas.getContext('2d', {alpha: false});
  const split = player.querySelector('#split');
  const seek = player.querySelector('#seek');
  const play = player.querySelector('#play');
  const sound = player.querySelector('#sound');
  const time = player.querySelector('output');
  const screen = player.querySelector('#screen');
  const error = player.querySelector('[role=alert]');
  const preview = new Image();
  preview.onload = draw;
  preview.src = 'media/preview.jpg';

  function draw() {
    const source = video.readyState >= 2 ? video : preview;
    if (source === preview && !preview.naturalWidth) return;
    const x = Math.round(960 * split.value / 100);
    context.drawImage(source, 0, 480, 960, 720, 0, 0, 960, 720);
    context.save();
    context.beginPath();
    context.rect(0, 0, x, 720);
    context.clip();
    context.drawImage(source, 0, 0, 640, 480, 0, 0, 960, 720);
    context.restore();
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

  split.oninput = () => {
    canvas.parentNode.style.setProperty('--x', split.value + '%');
    draw();
  };
  function drag(event) {
    const box = canvas.getBoundingClientRect();
    split.value = (event.clientX - box.left) / box.width * 100;
    split.oninput();
  }
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    drag(event);
  };
  canvas.onpointermove = event => {
    if (canvas.hasPointerCapture(event.pointerId)) drag(event);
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
      await video.play();
    } catch (reason) {
      if (reason.name !== 'AbortError') video.onerror();
    }
  };
  sound.onclick = () => {
    video.muted = !video.muted;
    sound.textContent = video.muted ? 'Включить звук' : 'Выключить звук';
  };
  screen.hidden = !document.fullscreenEnabled;
  screen.onclick = () => document.fullscreenElement ?
      document.exitFullscreen() : player.requestFullscreen();
  document.onfullscreenchange = () => {
    screen.textContent = document.fullscreenElement ? 'Свернуть' : 'На весь экран';
  };
  video.src = 'media/compare.mp4';
})();
