"""HTTP API of the power node (FastAPI). Conventions: docs/nodes.md; guide: docs/power.md."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated, Callable, Optional, Union

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from ..common.lease import RequestError
from ..common.server import Event, add_base_routes, add_page_routes, node_meta, setup_app, sse
from . import __version__
from .node import PowerNode
from .node import HISTORY_S
from .shutdown import CONFIRM, DELAY_DEFAULT_S, DELAY_MAX_S, DELAY_MIN_S
from .sources import HISTORY_FIELDS, STALE_S

TAGS = [
    {"name": "state", "description": "Sources (UPS, main), low-voltage status, the pending shutdown, events."},
    {"name": "shutdown", "description": "Remote shutdown of the Pi: confirm string, countdown, cancel."},
    {"name": "config", "description": "Low-voltage auto-shutdown settings; the CPU governor."},
]


class ShutdownIn(BaseModel):
    confirm: Optional[str] = Field(None, description=f'Must be exactly "{CONFIRM}".')
    reason: str = Field("", description="Why (optional; shown to everyone and logged).")
    by: str = Field("", description="Your name (logged next to the identity the robot resolves).")
    delay_s: float = Field(DELAY_DEFAULT_S, description=f"Countdown, {DELAY_MIN_S:.0f}..{DELAY_MAX_S:.0f} s.")
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"confirm": CONFIRM, "reason": "end of day", "by": "avery", "delay_s": 30}]})


class CpuIn(BaseModel):
    governor: str = Field(description="One of the kernel's governors (`GET /cpu` `governors`), e.g. ondemand, "
                                      "performance, schedutil.")
    by: str = ""


class CancelIn(BaseModel):
    by: str = ""
    reason: str = ""


class LowVoltageIn(BaseModel):
    enabled: bool
    volts: float = Field(description="Pack threshold, V (11-16; 13.2 = 3.3 V per cell).")
    hold_s: Optional[float] = Field(None, description="Seconds the pack must stay low (5-120).")
    cell_volts: Optional[float] = Field(None, description="Weakest-cell threshold, V (2.9-3.6; default 3.15, above "
                                                          "the UPS's own cutoff). null = keep the current value.")
    confirm: bool = Field(False, description="Needed to enable while the pack is already low and draining.")
    by: str = ""


# -- responses ---------------------------------------------------------------------------------

# An int or a float, passed through as is (values from a settings file, or mixed-type rows).
Number = Annotated[Union[int, float], WithJsonSchema({"type": "number"})]


class UpsInput(BaseModel):
    present: bool = Field(description="USB-C input power present (VBUS).")
    v: float = Field(description="V, input voltage.")
    a: float = Field(description="A, input current.")
    w: float = Field(description="W, input power.")


class UpsLinks(BaseModel):
    fuel_gauge: bool = Field(description="The HAT's MCU talks to the BQ4050 fuel gauge.")
    charger: bool = Field(description="The HAT's MCU talks to the IP2368 charger.")


class UpsControl(BaseModel):
    """Registers 0x40-0x43 as read (never written)."""
    auto_power_on: bool = Field(description="Power the Pi back on when input returns (0x40 bit 0).")
    watchdog: bool = Field(description="Watchdog enabled (0x40 bit 1).")
    address: Optional[int] = Field(description="I2C address the HAT answers on (0x41).")
    wd_timeout_s: Optional[int] = Field(description="s, watchdog timeout (0x42).")
    wd_delay_s: Optional[int] = Field(description="s, watchdog start-up delay (0x43).")


class PowerLossLimit(BaseModel):
    """The limit the power loss comes from."""
    kind: str = Field(description="cutoff (the weakest cell reaching the UPS's own cutoff) | cell (the low-voltage "
                                  "shutdown's weakest-cell threshold) | pack (its pack threshold).")
    cell: Optional[int] = Field(description="1-based cell number; null for the pack.")
    target_v: float = Field(description="V, the threshold.")
    v: float = Field(description="V, the trend's value now (cell or pack).")
    label: str = Field(description="e.g. `cell 3 → 3.05 V`, `pack → 13.20 V`.")


class PowerLoss(BaseModel):
    """Time until the Pi loses power and how (powerloss.py; docs/power.md, "Time until power loss"). From the
    weakest cell's voltage trend, not the fuel gauge. Refreshed every 5 s."""
    status: str = Field(description="draining (an estimate) | not_draining | estimating (draining, under 10 min "
                                    "of history) | no_data | shutdown_pending (a shutdown is scheduled: it comes "
                                    "first).")
    in_min: Optional[float] = Field(description="min until the Pi goes down (0.1 min resolution): a clean "
                                                "auto-shutdown's power-off step, or the UPS cutoff. null unless "
                                                "draining / shutdown_pending.")
    range_min: Optional[list[float]] = Field(description="min, [short, long] with a steeper and a gentler knee; "
                                                         "null unless draining.")
    at: Optional[float] = Field(description="Unix epoch s of `in_min`.")
    event: Optional[str] = Field(description="auto_shutdown (clean: the node's low-voltage shutdown fires first) | "
                                             "ups_cutoff (abrupt: the UPS cuts power) | shutdown (one is pending).")
    clean: Optional[bool] = Field(description="True for a clean shutdown, false for an abrupt cut.")
    limit: Optional[PowerLossLimit] = Field(description="What sets `in_min`.")
    cutoff_in_min: Optional[float] = Field(description="min until the weakest cell would reach the UPS cutoff "
                                                       "(whatever the auto-shutdown does).")
    blocked_reason: Optional[str] = Field(description="Why it ends in a UPS cutoff rather than a clean shutdown: "
                                                      "`auto-shutdown is off`, `auto-shutdown (cell 3 → 3.15 V) would "
                                                      "come too late`; null when clean.")
    method: str = Field(description="How it is estimated, in words.")
    confidence: Optional[str] = Field(description="low (the weakest cell is still on the plateau above 3.65 V: "
                                                  "the knee isn't visible yet, can be several times too long) | "
                                                  "medium (near the knee; errs short) | high (a pending shutdown).")
    note: Optional[str] = Field(description="What the confidence means, or the pending shutdown's reason.")
    cell: Optional[int] = Field(description="The weakest cell (1-based).")
    cell_v: Optional[float] = Field(description="V, its latest per-minute median.")
    slope_mv_min: Optional[float] = Field(description="mV/min it falls (window average; + = falling).")
    current_a: Optional[float] = Field(description="A, the pack's net current (latest per-minute median).")
    on_input: Optional[bool] = Field(description="Input present.")
    window_min: Optional[float] = Field(description="min of draining history used.")
    text: str = Field(description="One line for people, e.g. `power loss in ≈ 34 min: clean auto-shutdown (cell 3 "
                                  "→ 3.15 V)`, `power loss in ≈ 2 h 10 min: UPS cutoff (cell 3 → 3.05 V); "
                                  "auto-shutdown is off`, `not draining`.")


class PowerSource(BaseModel):
    """One power source (sources.py). Every source has the envelope (id .. age_s); a tether adds
    `note`; the UPS adds `model`, then, once it has a good reading, the common battery fields
    (percent .. remaining_mah; null when unknown) and the UPS-only ones. Keys a source does not
    have are absent, not null."""
    id: str = Field(description="Stable source id: ups | main | (later) aux.")
    type: str = Field(description="ups | tether | (later) battery.")
    role: str = Field(description="What it powers: pi (keeps the Pi up) | main (the robot) | aux.")
    telemetry: bool = Field(description="False when there is nothing to read (a bench tether).")
    ok: Optional[bool] = Field(description="The last read succeeded and is fresh; null without telemetry.")
    stale: bool = Field(description=f"The last good reading is older than {STALE_S:.0f} s.")
    error: Optional[str] = Field(description="The last read error; null if none.")
    age_s: Optional[float] = Field(description="s since the last good reading (0.1 s resolution); null if none.")
    note: Optional[str] = Field(None, description="Tether only: what it is.")
    model: Optional[str] = Field(None, description="UPS only: the hardware.")
    percent: Optional[int] = Field(None, description="%, state of charge (fuel gauge).")
    pack_v: Optional[float] = Field(None, description="V, pack voltage.")
    cells_v: Optional[list[float]] = Field(None, description="V, each cell.")
    current_a: Optional[float] = Field(None, description="A, pack current (+ = charging).")
    power_w: Optional[float] = Field(None, description="W, pack power (+ = charging).")
    charge_state: Optional[str] = Field(None, description="charging | full | discharging | idle.")
    charging: Optional[bool] = Field(None, description="The charger is charging.")
    fast_charge: Optional[bool] = Field(None, description="Fast charge active.")
    input_present: Optional[bool] = Field(None, description="Input power present.")
    runtime_min: Optional[int] = Field(None, description="The fuel gauge's min to empty while the charger bit is "
                                                         "off; null otherwise. Not the time until the Pi loses power "
                                                         "(a weak cell cuts it first): see `power_loss`.")
    runtime_source: Optional[str] = Field(None, description="gauge (the fuel gauge's time to empty) | estimate "
                                                            "(remaining mAh / current); null without a runtime.")
    time_to_full_min: Optional[int] = Field(None, description="min to full while charging; null otherwise.")
    remaining_mah: Optional[int] = Field(None, description="mAh, remaining capacity.")
    input: Optional[UpsInput] = Field(None, description="UPS only: USB-C input.")
    draining_on_input: Optional[bool] = Field(None, description="UPS only: input present but the pack net "
                                              "discharging (current below -0.05 A) in this reading: the load is "
                                              "more than the input supplies, while `charging` (the charger bit) "
                                              "can still be true. No hold; see `conditions` for the held span.")
    charger_state: Optional[str] = Field(None, description="UPS only: IP2368 state (standby | trickle charge | "
                                                           "constant current | constant voltage | waiting | full | "
                                                           "timeout | undefined).")
    links: Optional[UpsLinks] = Field(None, description="UPS only: the MCU's I2C links.")
    firmware: Optional[str] = Field(None, description="UPS only: HAT firmware version, e.g. `2.0`.")
    power_off_pending: Optional[bool] = Field(None, description="UPS only: the power-off trigger is armed (0x01 reads "
                                                                "0x55): power is cut ~30 s after it was written.")
    control: Optional[UpsControl] = Field(None, description="UPS only: power-on and watchdog registers.")
    power_loss: Optional[PowerLoss] = Field(None, description="UPS only (added; additive): time until the Pi loses "
                                                              "power and whether that is a clean auto-shutdown or "
                                                              "an abrupt UPS cutoff. Use this, not `runtime_min`.")


class LowVoltageOut(BaseModel):
    """Low-voltage auto-shutdown settings and status (lowvolt.py)."""
    enabled: bool = Field(description="Shut down when the pack stays low while net draining (whatever the charger's "
                                      "'charging' bit says).")
    volts: Number = Field(description="V, pack threshold.")
    hold_s: Number = Field(description="s the pack (or weakest cell) must stay below its threshold.")
    cell_volts: Number = Field(description="V, weakest-cell threshold (a weak cell reaches the UPS cutoff first).")
    status: str = Field(description="off | armed | no data: not acting | low (<why>): shutdown in N s unless it "
                                    "recovers | triggered: shutdown scheduled | shutdown cancelled; re-arms in N s "
                                    "if still low.")
    low: bool = Field(description="Enabled, and the last reading is draining with the pack or its weakest cell "
                                  "below its threshold.")
    reason: Optional[str] = Field(None, description="Why it is low (or last triggered), e.g. 'cell 3 at 3.12 V "
                                                    "below 3.15 V, draining 0.21 A although the charger reports "
                                                    "charging'; null when not low.")
    pack_v: Optional[float] = Field(description="V, the last pack reading the check saw; null if none (no fresh, "
                                                "valid reading).")
    min_cell_v: Optional[float] = Field(None, description="V, the weakest cell in the last reading.")
    range_v: list[float] = Field(description="V, [min, max] allowed for `volts`.")
    range_hold_s: list[float] = Field(description="s, [min, max] allowed for `hold_s`.")
    range_cell_v: list[float] = Field(description="V, [min, max] allowed for `cell_volts`.")
    first_run: bool = Field(description="No settings saved yet (off by default until the cutover, docs/power.md).")
    source: str = Field(description="The source checked (`ups`).")


class EStopResult(BaseModel):
    """One node's result of the shutdown's e-stop fan-out (frontend.app.estop_node)."""
    name: str = Field(description="Node instance name (`*` if the fan-out itself failed).")
    url: Optional[str] = Field(None, description="The e-stop URL posted to; null if none was.")
    status: str = Field(description="latched | skipped (not actuated) | failed | unreachable.")
    detail: Optional[str] = Field(None, description="Why, if not latched.")


class DelayBounds(BaseModel):
    default: float = Field(description="s.")
    min: float = Field(description="s.")
    max: float = Field(description="s.")


class LastShutdown(BaseModel):
    """The last shutdown that ended."""
    phase: Optional[str] = Field(description="cancelled | done | failed.")
    by: Optional[str] = Field(description="The name the requester typed.")
    client: Optional[str] = Field(description="The identity the node resolved for the requester.")
    source: Optional[str] = Field(description="web | local | low_voltage.")
    reason: Optional[str]
    requested_at: Optional[float] = Field(description="Unix epoch s.")
    at: Optional[float] = Field(description="Unix epoch s the power-off was due.")
    cancelled_by: Optional[str] = Field(description="Typed name of who cancelled it; null if not cancelled.")
    cancelled_client: Optional[str] = Field(description="Resolved identity of who cancelled it; null if not cancelled.")
    cancelled_at: Optional[float] = Field(description="Unix epoch s; null if not cancelled.")
    error: Optional[str] = Field(description="Why the power-off failed; null otherwise.")


class UpsCut(BaseModel):
    by: str = Field(description="hook: the systemd-shutdown hook arms the UPS as the power-off's last step; node: "
                                "the node arms it before `systemctl poweroff` (the hook is not installed).")
    hook: str = Field(description="The hook's path.")
    hook_installed: bool


class ShutdownState(BaseModel):
    """The shutdown: one flat shape whether or not one is pending. Every field except `pending`,
    `phase`, `confirm`, `delay_bounds_s` and `last` is null when idle."""
    pending: bool = Field(description="A shutdown is scheduled or under way.")
    phase: str = Field(description="idle | countdown | executing (e-stopping) | powering_off.")
    by: Optional[str] = Field(description="The name the requester typed (`?` if none).")
    client: Optional[str] = Field(description="The identity the node resolved (Tailscale identity, IP, or "
                                              "`local (unix socket)`; `power node` for the low-voltage monitor).")
    source: Optional[str] = Field(description="web | local | low_voltage.")
    reason: Optional[str]
    delay_s: Optional[float] = Field(description="s, the countdown requested.")
    requested_at: Optional[float] = Field(description="Unix epoch s.")
    at: Optional[float] = Field(description="Unix epoch s the power-off is due.")
    estop: Optional[list[EStopResult]] = Field(description="Per-node e-stop results once the countdown ended; "
                                                           "null before.")
    error: Optional[str] = Field(description="Why the power-off failed.")
    in_s: Optional[float] = Field(description="s until the deadline (0.1 s resolution; 0 once past).")
    confirm: str = Field(description="The confirm string POST /shutdown needs.")
    delay_bounds_s: DelayBounds = Field(description="Countdown default and bounds.")
    last: Optional[LastShutdown] = Field(description="The last shutdown that ended; null if none since the node "
                                                     "started.")
    ups_cut: Optional[UpsCut] = Field(None, description="Who tells the UPS to cut power at a power-off (`/state` "
                                                        "only; null under --fake).")


class AuditRecord(BaseModel):
    """One audit-log entry (shutdown.jsonl). Open-ended: the other keys depend on `event` (by, client,
    source, reason, status, detail, delay_s, results, error, before, after, ...)."""
    wall: float = Field(description="Unix epoch s (1 ms resolution).")
    time: str = Field(description="Local time, `%Y-%m-%d %H:%M:%S %z`.")
    event: str = Field(description="requested | refused | cancelled | cancel_refused | executing | estopped | "
                                   "powered_off | failed | low_voltage | cpu_governor.")
    model_config = ConfigDict(extra="allow")


class ShutdownWithLog(ShutdownState):
    log: list[AuditRecord] = Field(description="The last `n` audit-log entries, oldest first.")


class AuditLogOut(BaseModel):
    log: list[AuditRecord] = Field(description="The last `n` audit-log entries, oldest first.")


class HistoryLimits(BaseModel):
    """Thresholds of the anomaly spans the page marks on the history charts (powerlog.Watch's, without its hold)."""
    drain_a: float = Field(description="A: input present and current_a below this = draining on input.")
    cell_low_v: float = Field(description="V: cell_min_v below this = a low cell.")
    spread_v: float = Field(description="V: cell_spread_v above this = unbalanced cells.")


class HistoryOut(BaseModel):
    source: str = Field(description="The source id.")
    fields: list[str] = Field(description=f"Column names of `rows`: {', '.join(HISTORY_FIELDS)}.")
    interval_s: float = Field(description="s between rows (while the source has fresh readings).")
    now: float = Field(description="Server time.monotonic() (s) when this was built (the clock of the `t` column).")
    units: list[str] = Field(description="Unit of each column.")
    limits: HistoryLimits = Field(description="Anomaly thresholds for the columns.")
    rows: list[list[Optional[Number]]] = Field(
        description=f"Oldest first, one per {HISTORY_S:.0f} s within `seconds`: t (server monotonic s), wall (Unix "
                    "epoch s), percent, pack_v (V), current_a (A, + = charging), input_present (0/1), charging (0/1), "
                    "input_w (W, USB-C input), battery_w (W, pack net: + charging, - draining), load_w (W, derived: "
                    "input_w - battery_w, so converter losses count as load), cell_min_v (V), cell_spread_v (V, max - "
                    "min cell). A value a row restored from the disk log lacks is null.")


class ConditionSpan(BaseModel):
    """One condition powerlog.Watch reported (in memory: gone after a restart)."""
    key: str = Field(description="input | drain | cell_low | spread.")
    label: str = Field(description="input lost | draining on input | low cell | cells unbalanced.")
    active: bool = Field(description="Still going on (`end` is null).")
    start: float = Field(description="Unix epoch s it first held (before its hold time ran out).")
    end: Optional[float] = Field(description="Unix epoch s its end first held; null while active.")
    detail: str = Field(description="The reading when it started, e.g. `cell 3 3.25 V`, `-0.13 A, -2.0 W, input 14.6 W`.")


class CpuOut(BaseModel):
    """The CPU frequency governor (cpu.py). Without cpufreq only `available`, `governor`, `governors` and `error`."""
    available: bool = Field(description="cpufreq is there to read.")
    governor: Optional[str] = Field(description="The governor of every policy (`mixed` if they differ); null if "
                                                "unavailable.")
    governors: list[str] = Field(description="The governors the kernel offers (on every policy).")
    ghz: Optional[float] = Field(None, description="GHz, the clock now (policy 0).")
    ghz_range: Optional[list[Optional[float]]] = Field(None, description="GHz, [min, max] the governor may use.")
    transitions_s: Optional[float] = Field(None, description="Frequency changes per second since the read before "
                                                             "(at least 1 s earlier); null on the first read.")
    policies: Optional[int] = Field(None, description="cpufreq policies (1 on the Pi 5: all four cores).")
    saved: Optional[str] = Field(None, description="The saved choice, re-applied at startup; null if none.")
    helper_installed: Optional[bool] = Field(None, description="The root helper unit is installed (sudo sh "
                                                               "~/robot_utils/deploy/power/install.sh); without it "
                                                               "the governor can't be switched.")
    error: Optional[str] = Field(description="The last switch error, or why cpufreq is unavailable; null if none.")


class PowerState(BaseModel):
    state: str = Field(description="Short status for the landing tile, e.g. `UPS 59 % · charging`, `UPS 46 % · "
                                   "draining on input` (instead of the charger's `charging` while the pack drains on "
                                   "input), `SHUTDOWN in 22 s`, `UPS stale`, `UPS unavailable`, `no UPS`.")
    error: Optional[str] = Field(description="The UPS read error; null if fine.")
    fake: bool = Field(description="Simulated UPS (--fake): never powers anything off.")
    t: float = Field(description="Server time.monotonic() (s) when this state was built.")
    sources: list[PowerSource]
    low_voltage: LowVoltageOut
    shutdown: ShutdownState
    events: list[Event] = Field(description="Latest node events (up to 15), oldest first.")
    conditions: list[ConditionSpan] = Field(description="The latest conditions (up to 10), oldest first, as spans: "
                                                        "input lost, draining on input, low cell, cells unbalanced.")
    cpu: Optional[CpuOut] = Field(None, description="Added; additive: the CPU governor (same as `GET /cpu`, read at "
                                                    "most once a second). Absent when the node has no CPU control.")


def default_identify() -> Callable[[str], str]:
    """IP -> label, with the frontend's Tailscale identities (``tailscale whois``, cached)."""
    ids = None

    def identify(ip: str) -> str:
        nonlocal ids
        try:
            if ids is None:
                from ...frontend.observe import Identities
                ids = Identities()
            return ids.get(ip)["label"]
        except Exception:  # noqa: BLE001 - identity is best effort
            return ip
    return identify


def create_app(node: PowerNode, start: bool = True, identify: Optional[Callable[[str], str]] = None) -> FastAPI:
    identify = identify or default_identify()

    @asynccontextmanager
    async def lifespan(app):
        node.hub.attach(asyncio.get_running_loop())
        if start:
            node.start()
        yield
        node.close()

    app = FastAPI(
        title="Power node",
        description=(
            "Power for the robot. Today: the Pi's **UPS HAT (E)** (battery, input, charger) and the main "
            "supply, a bench **tether** with no telemetry. Later: main and auxiliary batteries, as more "
            "entries in `sources`.\n\n"
            "**Remote shutdown** (`POST /shutdown`) needs the exact confirm string `\"shutdown\"` (a reason is optional), "
            f"counts down ({DELAY_MIN_S:.0f}-{DELAY_MAX_S:.0f} s, default {DELAY_DEFAULT_S:.0f}), can be cancelled "
            "(`POST /shutdown/cancel`), then e-stops every actuated node and powers the Pi off. The robot is "
            "then unreachable until input power returns or someone power-cycles it. Every request is logged "
            "with the requester's identity (docs/power.md)."),
        version=__version__, lifespan=lifespan, openapi_tags=TAGS)
    setup_app(app)
    add_base_routes(app, lambda: {"node": "power", "state": node.state()["state"]})
    add_page_routes(app, node_meta("power", "Power", __version__, "power", actuated=False, fake=node.fake))

    async def who(request: Request) -> tuple[str, str, Optional[str]]:
        """(client label, source, rate-limit key). Through nginx (or the landing page's proxy): the
        LAST X-Forwarded-For hop, the address the proxy itself saw (earlier hops come from the client
        and can be forged), resolved to a Tailscale identity. Straight on the unix socket (the SSH
        CLI, scripts on the robot): local."""
        ip = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if ip:
            return await asyncio.to_thread(identify, ip), "web", ip
        host = request.client.host if request.client else ""
        if host:                                   # the debug TCP port (--port)
            return await asyncio.to_thread(identify, host), "web", host
        return "local (unix socket)", "local", None

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        from .page import PAGE
        return PAGE

    @app.get("/state", response_model=PowerState, response_model_exclude_unset=True, tags=["state"],
             summary="Sources, low-voltage status, pending shutdown, recent events")
    async def get_state():
        return node.state()

    @app.get("/events", tags=["state"], summary="Server-Sent Events: /state on every change and every 1 s",
             response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}},
                              "description": "Unnamed events; each `data:` line is the GET /state JSON (PowerState)."}})
    async def events():
        return StreamingResponse(sse(node.hub, node.state), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/history", response_model=HistoryOut, tags=["state"],
             summary="Recent readings of a source (one row per 30 s, up to 24 h)")
    async def history(source: str = Query("ups"), seconds: float = Query(86400, gt=0, le=86400)):
        return node.history_rows(source, seconds)

    @app.get("/shutdown", response_model=ShutdownWithLog, response_model_exclude_unset=True, tags=["shutdown"],
             summary="The pending shutdown (if any) and the audit log")
    async def get_shutdown(n: int = Query(30, ge=1, le=100)):
        return {**node.shutdown.public(), "log": node.audit.list(n)}

    @app.post("/shutdown", response_model=ShutdownState, response_model_exclude_unset=True, tags=["shutdown"],
              status_code=202,
              summary='Schedule a shutdown of the Pi (needs confirm: "shutdown")')
    async def post_shutdown(request: Request, body: ShutdownIn = ShutdownIn()):
        """Refused (and logged) without the exact confirm string (400), with a countdown out of range (422),
        while another shutdown is pending (409), or too often from one client (429). The reason is optional. At the
        deadline: e-stop every actuated node, then `systemctl poweroff`; the UPS cut is armed by the shutdown hook
        at the power-off's end (or by the node first, without the hook: `/state` `shutdown.ups_cut`)."""
        client, source, key = await who(request)
        return node.shutdown.request(confirm=body.confirm, reason=body.reason, by=body.by, client=client,
                                     source=source, delay_s=body.delay_s, rate_key=key)

    @app.post("/shutdown/cancel", response_model=ShutdownState, response_model_exclude_unset=True, tags=["shutdown"],
              summary="Cancel the pending shutdown (during the countdown)")
    async def cancel_shutdown(request: Request, body: CancelIn = CancelIn()):
        client, source, _ = await who(request)
        return node.shutdown.cancel(by=body.by, client=client, source=source, reason=body.reason)

    @app.get("/low_voltage", response_model=LowVoltageOut, tags=["config"],
             summary="Low-voltage auto-shutdown settings and status")
    async def get_low_voltage():
        return node.low.public(node.clock())

    @app.post("/low_voltage", response_model=LowVoltageOut, tags=["config"],
              summary="Change the low-voltage auto-shutdown settings")
    async def post_low_voltage(request: Request, body: LowVoltageIn):
        """Off by default until the old ups-dashboard service is retired (docs/power.md, Cutover).
        Enabling while the pack is already low (pack or weakest cell below its threshold) and draining needs
        `confirm: true`."""
        client, _, _ = await who(request)
        return node.set_low_voltage(body.enabled, body.volts, body.hold_s, body.confirm,
                                    (body.by or "?").strip()[:80], client, body.cell_volts)

    @app.get("/cpu", response_model=CpuOut, response_model_exclude_unset=True, tags=["config"],
             summary="CPU frequency governor, clock and frequency changes/s")
    async def get_cpu():
        if node.cpu is None:
            raise RequestError(404, "this power node has no CPU governor control")
        return await asyncio.to_thread(node.cpu.read)

    @app.post("/cpu", response_model=CpuOut, response_model_exclude_unset=True, tags=["config"],
              summary="Switch the CPU frequency governor (saved; re-applied at startup)")
    async def post_cpu(request: Request, body: CpuIn):
        """Runs the root helper unit (`systemctl start robot-cpu-governor@<governor>.service`; polkit lets the
        node's user start only that). 422: a governor the kernel doesn't offer; 503: no cpufreq, or the helper
        isn't installed; 502: the switch failed. Logged in the audit log and the events."""
        client, _, _ = await who(request)
        return await asyncio.to_thread(node.set_cpu_governor, body.governor, (body.by or "?").strip()[:80], client)

    @app.get("/log", response_model=AuditLogOut, response_model_exclude_unset=True, tags=["state"],
             summary="Audit log: shutdown requests, cancellations, outcomes, settings")
    async def get_log(n: int = Query(50, ge=1, le=100)):
        return {"log": node.audit.list(n)}

    return app
