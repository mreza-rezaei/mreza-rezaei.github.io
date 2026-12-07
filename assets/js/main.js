(function () {
  var root = document.documentElement;

  // ----- Dark / light theme -----
  document.getElementById('themeToggle').addEventListener('click', function () {
    var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    localStorage.setItem('theme', next);
  });

  // ----- Mobile menu -----
  var navLinks = document.getElementById('navLinks');
  document.getElementById('menuToggle').addEventListener('click', function () {
    navLinks.classList.toggle('open');
  });
  navLinks.querySelectorAll('.links-wrap a').forEach(function (a) {
    a.addEventListener('click', function () { navLinks.classList.remove('open'); });
  });

  // ----- Publication filters -----
  var buttons = document.querySelectorAll('.filters button');
  var pubs = document.querySelectorAll('#pubList .pub');
  function applyFilter(f) {
    buttons.forEach(function (b) { b.classList.toggle('on', b.dataset.filter === f); });
    pubs.forEach(function (p) {
      p.hidden = !(f === 'all' || p.dataset.tags.split(' ').indexOf(f) !== -1);
    });
  }
  buttons.forEach(function (b) {
    b.addEventListener('click', function () { applyFilter(b.dataset.filter); });
  });
  // Clicking a research-focus chip should always show its paper.
  document.querySelectorAll('a[href^="#pub-"]').forEach(function (a) {
    a.addEventListener('click', function () { applyFilter('all'); });
  });

  // ----- Highlight current section in nav -----
  var links = {};
  navLinks.querySelectorAll('.links-wrap a[href^="#"]').forEach(function (a) {
    links[a.getAttribute('href').slice(1)] = a;
  });
  if ('IntersectionObserver' in window) {
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting && links[e.target.id]) {
          Object.values(links).forEach(function (l) { l.classList.remove('active'); });
          links[e.target.id].classList.add('active');
        }
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    Object.keys(links).forEach(function (id) {
      var s = document.getElementById(id);
      if (s) obs.observe(s);
    });
  }

  document.getElementById('year').textContent = new Date().getFullYear();
})();
