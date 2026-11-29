"""Browser tests of the landing page at "/". Runs before test_ui.py, so the wardrobe is empty here:
the live sections (story gallery, "inside the AI") must show honest empty states, never fake data.
Console errors fail every test (see conftest)."""
from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.conftest import SCREENSHOTS

pytestmark = pytest.mark.e2e
expect.set_options(timeout=15_000)
NO_HSCROLL = "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth"
PALETTES = ["atelier", "midnight", "graphite", "porcelain", "sage"]


def open_landing(page: Page, palette: str | None = None) -> Page:
    if palette:
        # init scripts run on every navigation: only seed the starting palette, never overwrite a choice
        page.add_init_script(f"if (!localStorage.getItem('wardrobe.palette')) localStorage.setItem('wardrobe.palette', '{palette}')")
    page.goto("/")
    expect(page.locator("html")).to_have_class(re.compile(r"\bis-ready\b"))
    return page


def scene_ready(page: Page, canvas_id: str):
    """The 3D scene either renders (canvas sized) or degrades cleanly (no-webgl class)."""
    page.wait_for_function(f"""() => document.documentElement.classList.contains('no-webgl')
        || document.getElementById('{canvas_id}').width > 300""", timeout=25_000)


def test_hero_headline_ctas_and_dress_form(page: Page):
    open_landing(page)
    h1 = page.get_by_role("heading", level=1)
    expect(h1).to_contain_text("Your wardrobe.")
    expect(h1).to_contain_text("intelligence.")
    # the headline is actually on screen after the entrance animation (not translated out of view)
    page.wait_for_function("""() => [...document.querySelectorAll('.hero-title .line > span')]
        .every(s => { const t = new DOMMatrix(getComputedStyle(s).transform); return Math.abs(t.m42) < 1; })""")
    expect(page.get_by_role("link", name="Explore your wardrobe")).to_have_attribute("href", "/app#wardrobe")
    expect(page.get_by_role("link", name="Discover the AI")).to_have_attribute("href", "#ai")
    expect(page.locator(".hero-note")).to_contain_text("doesn't do virtual try-on")
    scene_ready(page, "atelier")


def test_five_palettes_apply_and_carry_into_the_app(page: Page):
    open_landing(page, "atelier")
    switch = page.locator(".nav-end [data-palette-switch]")
    expect(switch.get_by_role("button")).to_have_count(5)
    seen = set()
    for name in PALETTES:
        switch.locator(f"[data-palette-choice='{name}']").click()
        expect(page.locator("html")).to_have_attribute("data-palette", name)
        seen.add(page.evaluate("getComputedStyle(document.body).backgroundColor"))
    assert len(seen) == 5, f"palettes should all differ, got {seen}"
    page.goto("/app")
    expect(page.locator("html")).to_have_attribute("data-palette", "sage")
    expect(page.locator("[data-palette-switch] [aria-pressed='true']")).to_have_attribute("data-palette-choice", "sage")


def test_live_sections_show_honest_empty_states(page: Page):
    open_landing(page)
    page.locator("#story").scroll_into_view_if_needed()
    expect(page.locator("#story-gallery .gallery-empty")).to_contain_text("Your pieces will hang here")
    page.locator("#ai").scroll_into_view_if_needed()
    expect(page.locator("#ai-live .live-empty")).to_contain_text("Add a top and a bottom")
    expect(page.locator("#ai-live .live-empty a")).to_have_attribute("href", "/app#add")


def test_compatibility_map_is_interactive(page: Page):
    open_landing(page)
    page.get_by_role("navigation", name="Sections").get_by_role("link", name="Compatibility map").click()
    expect(page.locator("#map")).to_be_in_viewport()
    scene_ready(page, "space")
    if page.evaluate("document.documentElement.classList.contains('no-webgl')"):
        pytest.skip("WebGL unavailable in this browser; the fallback path is covered by the scene_ready check")
    chips = page.locator("#map-filters .chip")
    expect(chips).to_have_count(6)                       # 5 app categories + accessories, from the real data
    counts = sum(int(c.replace(",", "")) for c in page.locator("#map-filters .chip small").all_inner_texts())
    assert counts == 3106, counts                       # every real point accounted for (desktop shows all)
    first = chips.first
    first.click()
    expect(first).to_have_attribute("aria-pressed", "false")
    first.click()
    expect(first).to_have_attribute("aria-pressed", "true")
    info = page.locator("#map-info")
    expect(info).to_contain_text("A real outfit of")
    before = info.inner_text()
    for _ in range(3):                                   # outfits differ, so a few "next" presses must change it
        page.get_by_role("button", name="Next outfit").click()
        if info.inner_text() != before:
            break
    assert info.inner_text() != before
    page.get_by_role("button", name="Zoom in").click()
    page.get_by_role("button", name="Zoom out").click()
    page.get_by_role("button", name="Reset view").click()


def test_results_counters_and_nav(page: Page):
    open_landing(page)
    page.get_by_role("navigation", name="Sections").get_by_role("link", name="Results").click()
    expect(page.locator("#results [data-count]").first).to_have_text("0.894")
    page.get_by_role("banner").get_by_role("link", name="Open the stylist").click()
    expect(page).to_have_url(re.compile(r"/app$"))
    expect(page.get_by_role("tab", name="Get Styled")).to_be_visible()


def test_mobile_layout_and_menu(make_page):
    page = make_page(width=360, height=780)
    open_landing(page, "porcelain")
    assert page.evaluate(NO_HSCROLL), "landing page scrolls horizontally at 360px"
    menu_btn = page.get_by_role("button", name="Open menu")
    menu_btn.click()
    menu = page.locator("#mobile-menu")
    expect(menu).to_be_visible()
    page.keyboard.press("Escape")
    expect(menu).to_be_hidden()
    expect(menu_btn).to_be_focused()
    menu_btn.click()
    menu.get_by_role("link", name="The AI").click()
    expect(menu).to_be_hidden()
    expect(page.locator("#ai")).to_be_in_viewport()
    # the map canvas never covers its own controls on small screens
    page.locator("#map").scroll_into_view_if_needed()
    expect(page.get_by_role("button", name="Next outfit")).to_be_visible()
    assert page.evaluate(NO_HSCROLL)
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    page.evaluate("scrollTo(0, 0)")
    page.wait_for_timeout(1200)
    page.screenshot(path=str(SCREENSHOTS / "landing-mobile-porcelain.png"))


def test_reduced_motion_shows_hero_text_immediately(make_page):
    page = make_page(reduced_motion="reduce")
    open_landing(page)
    expect(page.locator(".hero-sub")).to_have_css("opacity", "1")
    expect(page.locator(".float-card").first).to_be_attached()


@pytest.mark.parametrize("palette", PALETTES)
def test_desktop_screenshots_per_palette(make_page, palette):
    page = make_page(width=1440, height=900, reduced_motion="no-preference")
    open_landing(page, palette)
    scene_ready(page, "atelier")
    page.wait_for_timeout(2600)                           # let the entrance and the scene settle
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(SCREENSHOTS / f"landing-{palette}.png"))
    assert page.evaluate(NO_HSCROLL)
