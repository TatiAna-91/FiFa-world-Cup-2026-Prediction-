/**
 * FIFA World Cup 2026 — AI Prediction Dashboard
 * Main JavaScript: API calls, animations, and interactivity
 */

// ═══════════════════════════════════════════════════════════
// INITIALIZATION
// ═══════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    loadTeams();
    loadSimulationResults();
    loadEDAImages();
    initNavbar();
    initCounters();
    initScrollAnimations();
});


// ═══════════════════════════════════════════════════════════
// TEAM LOADING
// ═══════════════════════════════════════════════════════════

async function loadTeams() {
    try {
        const res = await fetch('/api/teams');
        const data = await res.json();
        const teamA = document.getElementById('team-a');
        const teamB = document.getElementById('team-b');

        data.teams.forEach(team => {
            const optA = new Option(team, team);
            const optB = new Option(team, team);
            teamA.add(optA);
            teamB.add(optB);
        });

        // Set some defaults
        setDefaultTeam(teamA, 'Netherlands', 'Brazil');
        setDefaultTeam(teamB, 'Morocco', 'Argentina');

    } catch (err) {
        console.error('Failed to load teams:', err);
    }
}

function setDefaultTeam(selectEl, primary, fallback) {
    const options = Array.from(selectEl.options).map(o => o.value);
    if (options.includes(primary)) selectEl.value = primary;
    else if (options.includes(fallback)) selectEl.value = fallback;
}


// ═══════════════════════════════════════════════════════════
// MATCH PREDICTION
// ═══════════════════════════════════════════════════════════

async function predictMatch() {
    const teamA = document.getElementById('team-a').value;
    const teamB = document.getElementById('team-b').value;

    if (!teamA || !teamB) {
        showToast('Please select both teams');
        return;
    }
    if (teamA === teamB) {
        showToast('Please select two different teams');
        return;
    }

    // Show loading state
    const btn = document.getElementById('predict-btn');
    const btnText = btn.querySelector('.predict-btn-text');
    const btnLoader = btn.querySelector('.predict-btn-loader');
    btnText.style.display = 'none';
    btnLoader.style.display = 'flex';
    btn.disabled = true;

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ team_a: teamA, team_b: teamB })
        });
        const data = await res.json();

        if (data.error) {
            showToast(data.error);
            return;
        }

        displayPrediction(data);
        displayTeamStats('stats-a', data.stats_a, teamA);
        displayTeamStats('stats-b', data.stats_b, teamB);

    } catch (err) {
        console.error('Prediction failed:', err);
        showToast('Prediction failed. Make sure the server is running.');
    } finally {
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
        btn.disabled = false;
    }
}

function displayPrediction(data) {
    const resultDiv = document.getElementById('prediction-result');
    resultDiv.style.display = 'block';

    // Animate in
    resultDiv.style.animation = 'none';
    resultDiv.offsetHeight; // trigger reflow
    resultDiv.style.animation = 'slideUp 0.5s ease-out';

    document.getElementById('result-team-a').textContent = data.team_a;
    document.getElementById('result-team-b').textContent = data.team_b;

    const scoreEl = document.getElementById('predicted-score');
    if (scoreEl) {
        scoreEl.textContent = data.predicted_score || '-';
    }

    // Animate probability bars
    setTimeout(() => {
        document.getElementById('prob-bar-a').style.width = data.prob_a + '%';
        document.getElementById('prob-bar-draw').style.width = data.prob_draw + '%';
        document.getElementById('prob-bar-b').style.width = data.prob_b + '%';
    }, 100);

    // Animate numbers
    animateValue('prob-a', 0, data.prob_a, 1000);
    animateValue('prob-draw', 0, data.prob_draw, 1000);
    animateValue('prob-b', 0, data.prob_b, 1000);

    // Generate insight text
    const insight = generateInsight(data);
    document.getElementById('result-insight').innerHTML = insight;

    // Scroll to result
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function generateInsight(data) {
    const { team_a, team_b, prob_a, prob_b, prob_draw, stats_a, stats_b } = data;
    let text = '';

    if (prob_a > prob_b) {
        const diff = (prob_a - prob_b).toFixed(1);
        text = `<strong>🔮 AI Analysis:</strong> <strong>${team_a}</strong> is favored to win with a ${diff}% advantage. `;
    } else if (prob_b > prob_a) {
        const diff = (prob_b - prob_a).toFixed(1);
        text = `<strong>🔮 AI Analysis:</strong> <strong>${team_b}</strong> is favored to win with a ${diff}% advantage. `;
    } else {
        text = `<strong>🔮 AI Analysis:</strong> This is an extremely close match. `;
    }

    if (stats_a && stats_b) {
        const rankA = Math.round(stats_a.rank);
        const rankB = Math.round(stats_b.rank);
        text += `FIFA Rankings: ${team_a} (#${rankA}) vs ${team_b} (#${rankB}). `;

        if (stats_a.form > stats_b.form + 0.1) {
            text += `${team_a} comes in with better recent form.`;
        } else if (stats_b.form > stats_a.form + 0.1) {
            text += `${team_b} comes in with better recent form.`;
        } else {
            text += `Both teams are in similar form heading into this match.`;
        }
    }

    return text;
}

function displayTeamStats(containerId, stats, teamName) {
    const container = document.getElementById(containerId);
    if (!stats) return;

    container.innerHTML = `
        <div class="team-stat-grid">
            <div class="team-stat-item">
                <div class="team-stat-value">#${Math.round(stats.rank)}</div>
                <div class="team-stat-key">FIFA Rank</div>
            </div>
            <div class="team-stat-item">
                <div class="team-stat-value">${(stats.win_pct * 100).toFixed(0)}%</div>
                <div class="team-stat-key">Win Rate</div>
            </div>
            <div class="team-stat-item">
                <div class="team-stat-value">${stats.avg_goals_scored.toFixed(1)}</div>
                <div class="team-stat-key">Avg Goals</div>
            </div>
            <div class="team-stat-item">
                <div class="team-stat-value">${(stats.form * 100).toFixed(0)}%</div>
                <div class="team-stat-key">Form</div>
            </div>
        </div>
    `;
}


// ═══════════════════════════════════════════════════════════
// SIMULATION RESULTS
// ═══════════════════════════════════════════════════════════

async function loadSimulationResults() {
    const grid = document.getElementById('simulation-grid');

    try {
        const res = await fetch('/api/simulation');
        const data = await res.json();

        if (data.error) {
            grid.innerHTML = `<div class="loading-state"><p>${data.error}</p></div>`;
            return;
        }

        grid.innerHTML = '';
        const maxProb = data.results[0]?.win_prob || 1;

        data.results.forEach((item, idx) => {
            const card = document.createElement('div');
            card.className = 'sim-card';
            if (idx === 0) card.classList.add('gold');
            else if (idx === 1) card.classList.add('silver');
            else if (idx === 2) card.classList.add('bronze');

            const medal = idx === 0 ? '🥇' : idx === 1 ? '🥈' : idx === 2 ? '🥉' : `#${idx + 1}`;
            const barWidth = maxProb > 0 ? (item.win_prob / maxProb * 100) : 0;

            card.innerHTML = `
                <div class="sim-rank">${medal}</div>
                <div class="sim-team">${item.team}</div>
                <div class="sim-prob">${item.win_prob.toFixed(1)}%</div>
                <div class="sim-bar">
                    <div class="sim-bar-fill" style="width: 0%"></div>
                </div>
                <div class="sim-stages">
                    <span>SF: <span class="sim-stage-val">${item.semi_prob.toFixed(1)}%</span></span>
                    <span>F: <span class="sim-stage-val">${item.final_prob.toFixed(1)}%</span></span>
                </div>
            `;

            card.style.animationDelay = `${idx * 0.05}s`;
            card.classList.add('animate-in');
            grid.appendChild(card);

            // Animate bar
            setTimeout(() => {
                const bar = card.querySelector('.sim-bar-fill');
                bar.style.width = barWidth + '%';
            }, 300 + idx * 50);
        });

    } catch (err) {
        grid.innerHTML = `<div class="loading-state"><p>Could not load simulation results. Run the prediction engine first.</p></div>`;
    }
}


// ═══════════════════════════════════════════════════════════
// EDA IMAGES
// ═══════════════════════════════════════════════════════════

async function loadEDAImages() {
    const gallery = document.getElementById('insights-gallery');

    try {
        const res = await fetch('/api/eda-images');
        const data = await res.json();

        if (!data.images || data.images.length === 0) {
            gallery.innerHTML = `<div class="loading-state"><p>No visualizations found. Run the prediction engine first.</p></div>`;
            return;
        }

        gallery.innerHTML = '';
        data.images.forEach((img, idx) => {
            const card = document.createElement('div');
            card.className = 'insight-card animate-in';
            card.style.animationDelay = `${idx * 0.1}s`;
            card.innerHTML = `
                <img src="/static/img/${img.filename}" alt="${img.title}" loading="lazy">
                <div class="insight-card-title">${img.title}</div>
            `;
            gallery.appendChild(card);
        });

    } catch (err) {
        gallery.innerHTML = `<div class="loading-state"><p>Could not load visualizations.</p></div>`;
    }
}


// ═══════════════════════════════════════════════════════════
// NAVBAR
// ═══════════════════════════════════════════════════════════

function initNavbar() {
    const navbar = document.getElementById('navbar');
    const links = document.querySelectorAll('.nav-link');

    window.addEventListener('scroll', () => {
        if (window.scrollY > 50) {
            navbar.classList.add('scrolled');
        } else {
            navbar.classList.remove('scrolled');
        }

        // Active section tracking
        const sections = ['hero', 'predictor', 'simulation', 'insights'];
        let current = '';

        sections.forEach(id => {
            const section = document.getElementById(id);
            if (section) {
                const rect = section.getBoundingClientRect();
                if (rect.top <= 200 && rect.bottom > 200) {
                    current = id;
                }
            }
        });

        links.forEach(link => {
            link.classList.remove('active');
            if (link.dataset.section === current) {
                link.classList.add('active');
            }
        });
    });
}


// ═══════════════════════════════════════════════════════════
// COUNTERS
// ═══════════════════════════════════════════════════════════

function initCounters() {
    const counters = document.querySelectorAll('.stat-number');
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const target = parseInt(entry.target.dataset.count);
                animateCounter(entry.target, target);
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.5 });

    counters.forEach(counter => observer.observe(counter));
}

function animateCounter(element, target) {
    let current = 0;
    const duration = 2000;
    const step = target / (duration / 16);

    const timer = setInterval(() => {
        current += step;
        if (current >= target) {
            current = target;
            clearInterval(timer);
        }
        element.textContent = Math.floor(current).toLocaleString();
    }, 16);
}


// ═══════════════════════════════════════════════════════════
// SCROLL ANIMATIONS
// ═══════════════════════════════════════════════════════════

function initScrollAnimations() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('animate-in');
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.section-header, .predictor-container, .prediction-result')
        .forEach(el => observer.observe(el));
}


// ═══════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════

function animateValue(elementId, start, end, duration) {
    const el = document.getElementById(elementId);
    const range = end - start;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease out
        const easeOut = 1 - Math.pow(1 - progress, 3);
        const current = start + range * easeOut;
        el.textContent = current.toFixed(1) + '%';
        if (progress < 1) requestAnimationFrame(update);
    }

    requestAnimationFrame(update);
}

function showToast(message) {
    // Simple toast notification
    const existing = document.querySelector('.toast');
    if (existing) existing.remove();

    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.textContent = message;
    toast.style.cssText = `
        position: fixed;
        bottom: 30px;
        left: 50%;
        transform: translateX(-50%);
        padding: 12px 24px;
        background: rgba(255, 101, 132, 0.9);
        color: white;
        font-size: 14px;
        font-weight: 600;
        border-radius: 8px;
        z-index: 9999;
        animation: slideUp 0.3s ease-out;
        backdrop-filter: blur(10px);
    `;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 3000);
}
