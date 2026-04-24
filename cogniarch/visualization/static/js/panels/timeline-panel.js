/**
 * panels/timeline-panel.js
 * Timeline scrubber with emergence event markers.
 */

export class TimelinePanel {
  /**
   * @param {HTMLElement} container - Container element
   * @param {Object} dataSource - DataSource instance
   */
  constructor(container, dataSource) {
    this.container = container;
    this.dataSource = dataSource;
    this._setupUI();
  }

  /**
   * Build UI using safe DOM methods.
   */
  _setupUI() {
    this.container.textContent = '';

    const isLive = this.dataSource.mode === 'live';
    const maxTicks = isLive ? 0 : this.dataSource.getTotalTicks();

    // Wrapper for scrubber + markers overlay
    const wrapper = document.createElement('div');
    wrapper.style.cssText = isLive
      ? 'position: relative; width: 120px;'
      : 'position: relative; flex: 1;';

    // Range input
    this.scrubber = document.createElement('input');
    this.scrubber.type = 'range';
    this.scrubber.id = 'timeline-scrubber';
    this.scrubber.min = '0';
    this.scrubber.max = String(maxTicks);
    this.scrubber.value = '0';
    this.scrubber.style.cssText = 'width: 100%; accent-color: #06b6d4;';
    if (isLive) this.scrubber.disabled = true;

    // Markers overlay (sits on top of scrubber track, non-interactive)
    this.markersContainer = document.createElement('div');
    this.markersContainer.id = 'timeline-markers';
    this.markersContainer.style.cssText =
      'position: absolute; top: 0; left: 0; right: 0; height: 100%; pointer-events: none;';

    wrapper.appendChild(this.scrubber);
    wrapper.appendChild(this.markersContainer);

    // Label
    this.label = document.createElement('span');
    this.label.id = 'timeline-label';
    if (isLive) {
      this.label.style.cssText = 'font-size: 11px; color: #888;';
      this.label.textContent = 'live';
    } else {
      this.label.style.cssText =
        'font-size: 14px; font-weight: 500; min-width: 100px; text-align: right;';
      this.label.textContent = 'Tick: 0';
    }

    this.container.appendChild(wrapper);
    this.container.appendChild(this.label);
  }

  /**
   * Update timeline for current tick.
   * @param {number} tick - Current tick
   * @param {Object} renderCtx - Render context
   */
  update(tick, renderCtx) {
    if (this.dataSource.mode === 'live') {
      // Update scrubber max to show recent history
      const historySize = renderCtx.temporalBuffer?.size || 0;
      if (historySize > 0) {
        this.scrubber.max = historySize - 1;
        this.scrubber.value = historySize - 1;
        this.scrubber.disabled = false;
      }
      this.label.textContent = 'live';
    } else {
      // Dashboard mode: update scrubber position
      this.scrubber.value = tick;
      this.label.textContent = `Tick: ${tick}`;
    }

    // Draw markers if lens provides them
    if (renderCtx.activeLens) {
      const markers = renderCtx.activeLens.getTimelineMarkers(tick, renderCtx);
      this._drawMarkers(markers);
    }
  }

  /**
   * Draw event markers on the scrubber track using safe DOM methods.
   * @param {Array<{tick: number, label: string, color: string, shape: string}>} markers
   */
  _drawMarkers(markers) {
    if (!this.markersContainer) return;

    // Clear previous markers
    this.markersContainer.textContent = '';

    if (!markers || markers.length === 0) return;

    const min = parseInt(this.scrubber.min);
    const max = parseInt(this.scrubber.max);
    const range = max - min;
    if (range <= 0) return;

    for (const marker of markers) {
      const pct = ((marker.tick - min) / range) * 100;
      const dot = document.createElement('div');
      dot.title = marker.label || '';

      // Position dot along the track. Range inputs have ~8px thumb padding
      // on each side; use calc() to map percentage within the usable track.
      const isDiamond = marker.shape === 'diamond';
      dot.style.position = 'absolute';
      dot.style.top = '50%';
      dot.style.left = `calc(8px + (100% - 16px) * ${pct / 100})`;
      dot.style.width = '6px';
      dot.style.height = '6px';
      dot.style.borderRadius = isDiamond ? '1px' : '50%';
      dot.style.background = marker.color || '#fff';
      dot.style.transform = isDiamond
        ? 'translate(-50%, -50%) rotate(45deg)'
        : 'translate(-50%, -50%)';
      dot.style.opacity = '0.9';

      this.markersContainer.appendChild(dot);
    }
  }

  /**
   * Add event listener for scrubber changes.
   * @param {Function} callback - Called with new tick index
   */
  onScrub(callback) {
    if (this.scrubber) {
      this.scrubber.addEventListener('input', (e) => {
        callback(parseInt(e.target.value));
      });
    }
  }
}
