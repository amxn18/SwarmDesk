(() => {
  'use strict';

  let threadId = null;
  let pendingApproval = false;
  let busy = false;
  let eventTimer = null;

  const chat = document.querySelector('#chat');
  const events = document.querySelector('#events');
  const approval = document.querySelector('#approval');
  const approvalText = document.querySelector('#approvalText');
  const approvalMeta = document.querySelector('#approvalMeta');
  const form = document.querySelector('#form');
  const input = document.querySelector('#question');
  const send = document.querySelector('#send');
  const liveRegion = document.querySelector('#liveRegion');
  const status = document.querySelector('#conversationStatus');

  function setStatus(label, mode = '') {
    status.className = `status-pill${mode ? ` is-${mode}` : ''}`;
    status.replaceChildren();
    const dot = document.createElement('span');
    dot.className = 'status-dot';
    status.append(dot, document.createTextNode(label));
  }

  function clearWelcome() {
    chat.querySelector('.welcome-block')?.remove();
  }

  function appendSafeAnswer(element, text) {
    // Render the small Markdown subset the assistant uses without accepting HTML.
    const bold = /\*\*([^*]+)\*\*/g;
    let cursor = 0;
    let match;
    while ((match = bold.exec(text)) !== null) {
      element.append(document.createTextNode(text.slice(cursor, match.index)));
      const strong = document.createElement('strong');
      strong.textContent = match[1];
      element.append(strong);
      cursor = bold.lastIndex;
    }
    element.append(document.createTextNode(text.slice(cursor)));
  }

  function addBubble(text, role, options = {}) {
    clearWelcome();
    const element = document.createElement('div');
    element.className = `bubble ${role}${options.error ? ' error' : ''}`;
    if (role === 'ai') {
      const label = document.createElement('span');
      label.className = 'bubble-label';
      label.textContent = options.error ? 'NOTICE' : 'SWARMDESK';
      element.append(label);
    }
    const content = String(text);
    if (role === 'ai' && !options.error) appendSafeAnswer(element, content);
    else element.append(document.createTextNode(content));
    chat.append(element);
    chat.scrollTop = chat.scrollHeight;
    liveRegion.textContent = `${role === 'user' ? 'You' : 'SwarmDesk'}: ${String(text)}`;
  }

  async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error(`The server returned an unreadable response (${response.status}).`);
    }
    if (!response.ok) {
      const detail = payload?.detail;
      throw new Error(typeof detail === 'string' ? detail : `Request failed (${response.status}).`);
    }
    return payload;
  }

  function jsonPost(url, data) {
    return requestJson(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
  }

  function humanize(kind) {
    return String(kind || 'Agent update').replace(/[_-]+/g, ' ').replace(/\b\w/g, letter => letter.toUpperCase());
  }

  function shortDetail(detail) {
    if (detail === null || detail === undefined) return '';
    if (typeof detail === 'string') return detail;
    if (typeof detail !== 'object') return String(detail);
    const preferred = detail.message || detail.order_id || detail.policy || detail.decision || detail.status;
    if (preferred) return typeof preferred === 'object' ? JSON.stringify(preferred) : String(preferred);
    return Object.entries(detail)
      .filter(([key]) => !/question|prompt|secret|token|key/i.test(key))
      .slice(0, 3)
      .map(([key, value]) => `${key.replace(/_/g, ' ')}: ${typeof value === 'object' ? JSON.stringify(value) : value}`)
      .join(' · ');
  }

  async function refreshEvents() {
    if (!threadId) return;
    const requestedThread = threadId;
    try {
      const rows = await requestJson(`/api/events/${encodeURIComponent(requestedThread)}`);
      if (threadId !== requestedThread) return;
      events.replaceChildren();
      document.querySelector('#activityCount').textContent = String(rows.length);
      if (!rows.length) {
        const empty = document.createElement('div');
        empty.className = 'empty-activity';
        const line = document.createElement('span');
        line.className = 'empty-line';
        line.setAttribute('aria-hidden', 'true');
        const text = document.createElement('p');
        text.textContent = 'Agent steps will appear here as your request is handled.';
        empty.append(line, text);
        events.append(empty);
        return;
      }
      rows.forEach(row => {
        const item = document.createElement('div');
        item.className = 'event';
        const title = document.createElement('b');
        title.textContent = humanize(row.kind);
        item.append(title);
        const detailText = shortDetail(row.detail);
        if (detailText) {
          const detail = document.createElement('small');
          detail.textContent = detailText;
          item.append(detail);
        }
        events.append(item);
      });
      events.scrollTop = events.scrollHeight;
    } catch {
      // Activity is secondary; keep the conversation usable if this endpoint is unavailable.
    }
  }

  function watchEvents() {
    if (eventTimer) window.clearInterval(eventTimer);
    refreshEvents();
    eventTimer = window.setInterval(refreshEvents, 3000);
  }

  function setBusy(value) {
    busy = value;
    send.disabled = value;
    document.querySelector('#new').disabled = value;
    input.disabled = value || pendingApproval;
    document.querySelector('#yes').disabled = value;
    document.querySelector('#no').disabled = value;
    if (value) setStatus('Working', 'working');
    else if (pendingApproval) setStatus('Review needed', 'review');
    else setStatus('Ready');
  }

  function render(result) {
    threadId = result.thread_id;
    document.querySelector('#caseId').textContent = threadId;
    watchEvents();

    if (result.status === 'approval_required' && result.approval) {
      pendingApproval = true;
      approval.classList.remove('hidden');
      const request = result.approval;
      // Keep the reviewer UI human-readable; the API's instructions field contains
      // a Python-shaped resume payload that is useful for developers, not reviewers.
      approvalText.textContent = 'Review the order details, then approve or decline this refund.';
      const amount = Number(request.amount);
      const amountText = Number.isFinite(amount) ? `$${amount.toFixed(2)}` : 'Amount unavailable';
      approvalMeta.textContent = [request.order_id, amountText, request.order_status].filter(Boolean).join(' · ');
      input.placeholder = 'Please resolve the review above before continuing.';
      input.disabled = true;
      setStatus('Review needed', 'review');
      addBubble(`A refund for ${request.order_id || 'this order'} needs a human review. A reviewer can approve or decline it above.`, 'ai');
      return;
    }

    pendingApproval = false;
    approval.classList.add('hidden');
    input.placeholder = 'Write your message…';
    input.disabled = busy;
    if (result.answer) addBubble(result.answer, 'ai');
    setStatus('Ready');
  }

  async function submitQuestion(question) {
    const value = question.trim();
    if (!value || busy || pendingApproval) return;
    addBubble(value, 'user');
    input.value = '';
    input.style.height = 'auto';
    setBusy(true);
    try {
      const result = await jsonPost('/api/chat', { question: value, thread_id: threadId });
      render(result);
    } catch (error) {
      addBubble(error.message || 'Something went wrong. Please try again.', 'ai', { error: true });
      setStatus('Could not send');
    } finally {
      setBusy(false);
    }
  }

  async function decide(approved) {
    if (!threadId || busy || !pendingApproval) return;
    setBusy(true);
    try {
      const result = await jsonPost('/api/approve', { thread_id: threadId, approved });
      addBubble(approved ? 'Reviewer approved the refund.' : 'Reviewer declined the refund.', 'user');
      render(result);
    } catch (error) {
      addBubble(error.message || 'The review could not be recorded. Please try again.', 'ai', { error: true });
      setStatus('Review not saved');
    } finally {
      setBusy(false);
    }
  }

  function startNew() {
    if (busy) return;
    if (eventTimer) window.clearInterval(eventTimer);
    eventTimer = null;
    threadId = null;
    pendingApproval = false;
    approval.classList.add('hidden');
    chat.replaceChildren();
    events.replaceChildren();
    document.querySelector('#activityCount').textContent = '0';
    document.querySelector('#caseId').textContent = 'Not started';
    const welcome = document.createElement('div');
    welcome.className = 'welcome-block';
    const icon = document.createElement('div');
    icon.className = 'welcome-icon';
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent = '✳';
    const heading = document.createElement('h3');
    heading.textContent = 'Welcome to SwarmDesk';
    const copy = document.createElement('p');
    copy.textContent = 'Share your question and I’ll help you find the right next step.';
    const suggestions = document.createElement('div');
    suggestions.className = 'suggestions';
    suggestions.setAttribute('aria-label', 'Example questions');
    [
      ['Track an order', 'Where is order ORD-1002?'],
      ['Ask about returns', 'How long do I have to return an item?'],
      ['Request a refund', 'I want to request a refund'],
    ].forEach(([label, question]) => {
      const button = document.createElement('button');
      button.className = 'suggestion';
      button.type = 'button';
      button.dataset.question = question;
      button.append(document.createTextNode(label));
      const arrow = document.createElement('span');
      arrow.textContent = '↗';
      button.append(arrow);
      suggestions.append(button);
    });
    welcome.append(icon, heading, copy, suggestions);
    chat.append(welcome);
    const empty = document.createElement('div');
    empty.className = 'empty-activity';
    const line = document.createElement('span');
    line.className = 'empty-line';
    line.setAttribute('aria-hidden', 'true');
    const text = document.createElement('p');
    text.textContent = 'Agent steps will appear here as your request is handled.';
    empty.append(line, text);
    events.append(empty);
    input.value = '';
    input.disabled = false;
    input.placeholder = 'Write your message…';
    setStatus('Ready');
    input.focus();
  }

  form.addEventListener('submit', event => {
    event.preventDefault();
    submitQuestion(input.value);
  });

  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 100)}px`;
  });

  chat.addEventListener('click', event => {
    const suggestion = event.target.closest('[data-question]');
    if (suggestion) submitQuestion(suggestion.dataset.question);
  });

  document.querySelector('#new').addEventListener('click', startNew);
  document.querySelector('#yes').addEventListener('click', () => decide(true));
  document.querySelector('#no').addEventListener('click', () => decide(false));
})();
