"""Smoke test do Studio no Chromium, com vídeo e câmera sintéticos.

Execute: python tools/studio_smoke.py --browser <caminho para Chrome ou Edge>
Requer playwright no ambiente de desenvolvimento e FFmpeg no PATH.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from unittest.mock import patch
from zipfile import ZipFile

import cv2
from playwright.sync_api import expect, sync_playwright

from fixtures import make_clip, scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_blur.studio.server import StudioServer


class SyntheticCamera:
    def __init__(self):
        self.frame = 0

    def read(self):
        sleep(.035)
        self.frame += 1
        return True, scene(self.frame)

    def release(self):
        pass


def assert_audio(path):
    assert subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=codec_type", "-of", "default=nw=1:nk=1", str(path),
    ]).strip() == b"audio"


def assert_blur(source, output):
    captures = [cv2.VideoCapture(str(path)) for path in (source, output)]
    try:
        assert captures[0].get(cv2.CAP_PROP_FRAME_COUNT) == captures[1].get(cv2.CAP_PROP_FRAME_COUNT)
        original, processed = [capture.read() for capture in captures]
        assert original[0] and processed[0]
        difference = cv2.absdiff(original[1], processed[1])
        assert difference[110:240, 110:225].mean() > 5
    finally:
        for capture in captures:
            capture.release()


def run(root, browser_path, screenshots):
    fixture = root / "entrevista.mp4"
    make_clip(fixture, 640, 360, 30, 2)
    directory = root / "session"
    directory.mkdir()

    with StudioServer(directory) as server, sync_playwright() as playwright:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        browser = playwright.chromium.launch(executable_path=str(browser_path) if browser_path else None)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900}, accept_downloads=True)
            page.add_init_script("""window.showSaveFilePicker = async () => ({
                createWritable: async () => {
                    let size = 0;
                    return new WritableStream({
                        write(chunk) { size += chunk.byteLength; },
                        close() { document.body.dataset.savedBytes = size; }
                    });
                },
            });""")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(server.url)
            expect(page.get_by_text("Abra um vídeo para começar", exact=True)).to_be_visible()
            if screenshots:
                page.screenshot(path=str(screenshots / "studio-inicio.png"))

            page.locator("#fileInput").set_input_files(str(fixture))
            expect(page.locator("#projectName")).to_have_text(fixture.name)
            expect(page.locator("#frameCounter")).to_have_text("Frame 0")
            page.locator("#nextFrame").click()
            expect(page.locator("#frameCounter")).to_have_text("Frame 1")
            expect(page.locator("#exactFrame")).to_have_attribute("src", re.compile(r"frame\?n=1$"))
            assert page.request.get(server.url + page.locator("#exactFrame").get_attribute("src")).headers["content-type"] == "image/jpeg"

            project = page.request.get(server.url + "api/state").json()["project"]
            source = server.url + project["source"]
            partial = page.request.get(source, headers={"Range": "bytes=0-63"})
            assert partial.status == 206 and len(partial.body()) == 64
            invalid_origin = page.request.post(server.url + "api/live/start", headers={"Origin": "http://example.test"}, data={})
            assert invalid_origin.status == 403
            assert page.request.get(server.origin + "/api/state").status == 404

            page.route("**/source", lambda route: route.abort())
            page.reload()
            expect(page.locator("#proxyBtn")).to_be_visible()
            page.unroute("**/source")
            page.locator("#proxyBtn").click()
            expect(page.locator("#video")).to_have_attribute("src", re.compile(r"-preview\.mp4$"), timeout=30000)
            expect(page.locator("#proxyBtn")).to_be_hidden()
            page.locator("#nextFrame").click()

            page.locator("#analyzeBtn").click()
            expect(page.locator(".person-card").first).to_be_visible(timeout=30000)
            expect(page.locator("#analyzeBtn")).to_be_enabled()
            page.locator("#addRegion").click()
            expect(page.locator("#overlay")).to_have_class("overlay draw")
            box = page.locator("#overlay").bounding_box()
            x, y = box["x"], box["y"]
            page.mouse.move(x + box["width"] * .62, y + box["height"] * .30)
            page.mouse.down()
            page.mouse.move(x + box["width"] * .80, y + box["height"] * .68, steps=5)
            page.mouse.up()
            expect(page.locator("#modalTitle")).to_have_text("Adicionar região manual")
            page.locator("#modalConfirm").click()
            expect(page.locator(".region-card")).to_have_count(1)
            page.locator("[data-page=people]").click()
            if screenshots:
                page.screenshot(path=str(screenshots / "studio-projeto.png"))

            for chunked in (False, True):
                if chunked:
                    page.locator("#videoSettings details").filter(has_text="Desempenho e workers").locator("summary").click()
                    page.locator("[data-setting=chunked]").check()
                    page.locator("[data-setting=chunk_seconds]").fill("1")
                    page.locator("[data-setting=opencv_threads]").fill("1")
                page.locator("#exportBtn").click()
                with page.expect_download(timeout=60000) as downloading:
                    page.locator("#modalConfirm").click()
                output = root / ("parallel.mp4" if chunked else "sequential.mp4")
                downloading.value.save_as(output)
                assert_audio(output)
                assert_blur(fixture, output)
                expect(page.locator("#reviewOutput")).to_have_text("Ver original")
                expect(page.locator("#exportBtn")).to_be_enabled()

            page.locator("[data-page=overview]").click()
            page.get_by_role("button", name="Salvar como…").click()
            expect(page.locator("body")).to_have_attribute("data-saved-bytes", str(output.stat().st_size))

            page.locator("[data-page=audit]").click()
            page.get_by_role("button", name="Auditar saída").click()
            page.locator("#modalConfirm").click()
            expect(page.get_by_role("link", name="Abrir HTML")).to_be_visible(timeout=30000)
            href = page.get_by_role("link", name="ZIP").get_attribute("href")
            report = root / "audit.zip"
            report.write_bytes(page.request.get(server.url + href).body())
            with ZipFile(report) as archive:
                assert {"audit_report.html", "audit_report.csv"} <= set(archive.namelist())

            page.locator("#analyzeBtn").click()
            page.locator("#cancelJob").click(timeout=3000)
            expect(page.locator("#statusText")).to_have_text("Operação interrompida.", timeout=30000)

            page.locator("#exportBtn").click()
            page.locator("#modalConfirm").click()
            page.locator("#cancelJob").click()
            expect(page.locator("#statusText")).to_have_text("Operação interrompida.", timeout=30000)

            with patch("video_blur.camera.open_capture", return_value=SyntheticCamera()):
                page.locator("[data-page=realtime]").click()
                page.locator("[data-camera=record]").check()
                page.locator("#sideContent [data-action=camera-start]").click()
                expect(page.get_by_text("Câmera em execução", exact=True)).to_be_visible(timeout=15000)
                expect(page.locator("#liveFrame")).to_be_visible()
                if screenshots:
                    page.screenshot(path=str(screenshots / "studio-camera.png"))
                page.locator("#sideContent [data-action=draw]").click()
                expect(page.locator("#overlay")).to_have_class("overlay draw")
                box = page.locator("#overlay").bounding_box()
                page.mouse.move(box["x"] + box["width"] * .60, box["y"] + box["height"] * .25)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"] * .80, box["y"] + box["height"] * .70, steps=5)
                page.mouse.up()
                expect(page.locator("#overlay")).not_to_have_class("overlay draw")
                page.locator("#sideContent [data-action=camera-clear]").click()
                page.locator("#sideContent [data-action=camera-stop]").click()
                recording = page.get_by_role("link", name="Salvar gravação")
                expect(recording).to_be_visible(timeout=15000)
                first_href = recording.get_attribute("href")
                data = page.request.get(server.url + first_href)
                assert data.ok and len(data.body()) > 0
                with page.expect_download() as downloading:
                    recording.click()
                camera_file = root / "camera.mp4"
                downloading.value.save_as(camera_file)
                capture = cv2.VideoCapture(str(camera_file))
                try:
                    ok, image = capture.read()
                    assert ok
                    difference = cv2.absdiff(scene(2), image)
                    assert difference[110:240, 110:225].mean() > 5, "A gravação da câmera não apresenta o desfoque esperado"
                finally:
                    capture.release()

                page.route("**/api/live/start", lambda route: route.fulfill(
                    status=400, content_type="application/json", body='{"error":"falha de teste"}'))
                page.locator("#sideContent [data-action=camera-start]").click()
                expect(page.get_by_text("falha de teste", exact=True).first).to_be_visible()
                expect(page.get_by_role("link", name="Salvar gravação")).to_have_attribute("href", first_href)
                page.unroute("**/api/live/start")

            class InterruptedCamera(SyntheticCamera):
                def read(self):
                    if self.frame >= 15:
                        return False, None
                    return super().read()

            with patch("video_blur.camera.open_capture", return_value=InterruptedCamera()):
                page.locator("#sideContent [data-action=camera-start]").click()
                expect(page.get_by_text("Falha durante a captura", exact=True)).to_be_visible(timeout=15000)
                partial = page.get_by_role("link", name=re.compile("Salvar gravação .*parcial"))
                expect(partial).to_be_visible(timeout=15000)
                with page.expect_download() as downloading:
                    partial.click()
                partial_file = root / "camera-parcial.mp4"
                downloading.value.save_as(partial_file)
                assert page.request.get(server.url + first_href).body() == camera_file.read_bytes()
                cap = cv2.VideoCapture(str(partial_file))
                try:
                    assert cap.isOpened() and cap.read()[0]
                finally:
                    cap.release()

            assert not errors, errors
            print("Studio: upload, frames, análise, região, exportações, auditoria, cancelamento e câmera OK.")
        finally:
            browser.close()
            server.shutdown()
            server.studio.close()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="studio-smoke-") as temporary:
        run(Path(temporary), args.browser, args.screenshots)


if __name__ == "__main__":
    main()
