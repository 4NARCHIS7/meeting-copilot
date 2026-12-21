// The list of meetings: one copy for the side panel, the archive and the replay picker.

import { getJSON, RECONNECTED } from "./api.mjs";
import { useEffect, useState } from "./vendor/preact-hooks.mjs";

const CHANGED = "mc:meetings";
let meetings = null; // null until the first answer
let error = null;
let latest = 0; // only the newest request may answer

// Asks the server again. Called after anything that adds, renames or removes a meeting.
export async function reloadMeetings() {
  const mine = ++latest;
  try {
    const data = await getJSON("/api/meetings?cards=1");
    if (mine !== latest) return;
    meetings = data.meetings;
    error = null;
  } catch (exc) {
    if (mine !== latest) return;
    error = exc;
  }
  dispatchEvent(new Event(CHANGED));
}

export function useMeetings() {
  const [, redraw] = useState(0);
  useEffect(() => {
    const update = () => redraw((n) => n + 1);
    addEventListener(CHANGED, update);
    return () => removeEventListener(CHANGED, update);
  }, []);
  return { meetings, error };
}

// The app calls this once; the pages only read.
export function useMeetingsLoader() {
  useEffect(() => {
    reloadMeetings();
    addEventListener(RECONNECTED, reloadMeetings);
    return () => removeEventListener(RECONNECTED, reloadMeetings);
  }, []);
}

function dayOf(iso) {
  const date = new Date(iso?.length === 10 ? `${iso}T00:00:00` : iso || Number.NaN);
  return Number.isNaN(date.getTime()) ? null : date;
}

// [{label, meetings}] in the order given (newest first): today, yesterday, the last week,
// then by month.
export function groupByDate(list, now = new Date()) {
  const groups = [];
  for (const meeting of list) {
    const label = groupLabel(dayOf(meeting.started_at), now);
    const last = groups[groups.length - 1];
    if (last?.label === label) last.meetings.push(meeting);
    else groups.push({ label, meetings: [meeting] });
  }
  return groups;
}

function groupLabel(date, now) {
  if (!date) return "Без даты";
  const daysAgo = (n) => new Date(now.getFullYear(), now.getMonth(), now.getDate() - n);
  if (date >= daysAgo(0)) return "Сегодня";
  if (date >= daysAgo(1)) return "Вчера";
  if (date >= daysAgo(7)) return "Последние 7 дней";
  const month = date.toLocaleDateString("ru-RU", { month: "long" });
  const name = month[0].toUpperCase() + month.slice(1);
  return date.getFullYear() === now.getFullYear() ? name : `${name} ${date.getFullYear()}`;
}

// "26 ноября" this year, "26 ноября 2025" before it.
export function dayLabel(iso, now = new Date()) {
  const date = dayOf(iso);
  if (!date) return iso || "";
  const parts = { day: "numeric", month: "long" };
  if (date.getFullYear() === now.getFullYear()) return date.toLocaleDateString("ru-RU", parts);
  return `${date.toLocaleDateString("ru-RU", parts)} ${date.getFullYear()}`;
}
