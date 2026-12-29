// A square to write in with a finger, a pen or a mouse. pad.strokes: [[[x, y, ms], ...], ...], x and y from 0 to 1000.
export class Pad {
  constructor(canvas, changed) {
    this.canvas = canvas;
    this.changed = changed;
    this.strokes = [];
    this.pointer = null; // 'touch', 'pen' or 'mouse' of the last stroke
    this.active = null;
    // without this Chrome on Android loses quick taps on the buttons after a stroke; the buttons need touch-action: manipulation for the same reason
    canvas.addEventListener('touchstart', e => e.preventDefault(), { passive: false });
    canvas.addEventListener('pointerdown', e => {
      if (this.active !== null || e.button > 0) return;
      e.preventDefault();
      canvas.setPointerCapture(e.pointerId);
      this.active = e.pointerId;
      this.pointer = e.pointerType;
      if (!this.strokes.length) this.start = e.timeStamp;
      this.strokes.push([this.at(e)]);
      this.draw();
    });
    canvas.addEventListener('pointermove', e => {
      if (e.pointerId !== this.active) return;
      const events = e.getCoalescedEvents?.() ?? [];
      for (const q of events.length ? events : [e]) this.strokes.at(-1).push(this.at(q));
      this.draw();
    });
    const end = e => {
      if (e.pointerId !== this.active) return;
      this.active = null;
      this.changed();
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);
    new ResizeObserver(() => this.draw()).observe(canvas);
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.draw());
  }

  at(e) {
    const box = this.canvas.getBoundingClientRect(), round = v => Math.round(v * 10000) / 10;
    return [round((e.clientX - box.left) / box.width), round((e.clientY - box.top) / box.height), Math.round(e.timeStamp - this.start)];
  }

  undo() { this.strokes.pop(); this.draw(); this.changed(); }
  clear() { this.strokes = []; this.draw(); this.changed(); }

  draw() { // willReadFrequently: drawn without the graphics chip, which on some phones shows nothing
    const side = Math.round(this.canvas.clientWidth * devicePixelRatio), g = this.canvas.getContext('2d', { willReadFrequently: true }), look = getComputedStyle(this.canvas);
    if (this.canvas.width !== side || this.canvas.height !== side) this.canvas.width = this.canvas.height = side;
    g.clearRect(0, 0, side, side);
    g.strokeStyle = look.getPropertyValue('--line') || 'silver';
    g.lineWidth = Math.max(1, side / 440);
    g.setLineDash([side / 60, side / 60]);
    g.beginPath();
    g.moveTo(side / 2, 0); g.lineTo(side / 2, side); g.moveTo(0, side / 2); g.lineTo(side, side / 2);
    g.stroke();
    g.setLineDash([]);
    g.strokeStyle = g.fillStyle = look.getPropertyValue('--ink') || look.color;
    g.lineWidth = side / 42;
    g.lineCap = g.lineJoin = 'round';
    const k = side / 1000;
    for (const s of this.strokes) {
      g.beginPath();
      if (s.length === 1) { g.arc(s[0][0] * k, s[0][1] * k, g.lineWidth / 2, 0, 7); g.fill(); continue; }
      s.forEach(([x, y], i) => (i ? g.lineTo(x * k, y * k) : g.moveTo(x * k, y * k)));
      g.stroke();
    }
  }
}
