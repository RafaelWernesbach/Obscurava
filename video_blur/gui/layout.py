"""Componentes e disposição da janela principal."""

import tkinter as tk
from tkinter import ttk

from .widgets import PREVIEW_MAX_HEIGHT, PREVIEW_MAX_WIDTH


def add_spinbox(parent, label, variable, row, column, start, end):
    ttk.Label(parent, text=label).grid(
        row=row,
        column=column,
        sticky="w",
        padx=(0 if column == 1 else 16, 4)
    )
    ttk.Spinbox(
        parent,
        from_=start,
        to=end,
        textvariable=variable,
        width=8
    ).grid(row=row, column=column + 1, sticky="w")


def build_ui(view):
    view.root.columnconfigure(0, weight=1)
    view.root.rowconfigure(0, weight=1)

    main = ttk.Frame(view.root, padding=12)
    main.grid(row=0, column=0, sticky="nsew")
    main.columnconfigure(0, weight=1)
    main.rowconfigure(3, weight=1)

    files = ttk.LabelFrame(main, text="Arquivos", padding=10)
    files.grid(row=0, column=0, sticky="ew")
    files.columnconfigure(1, weight=1)

    ttk.Label(files, text="Entrada").grid(row=0, column=0, sticky="w")
    ttk.Entry(files, textvariable=view.input_var).grid(
        row=0,
        column=1,
        sticky="ew",
        padx=8
    )
    ttk.Button(
        files,
        text="Abrir",
        command=view.choose_input
    ).grid(row=0, column=2)

    ttk.Label(files, text="Saida").grid(
        row=1,
        column=0,
        sticky="w",
        pady=(8, 0)
    )
    ttk.Entry(files, textvariable=view.output_var).grid(
        row=1,
        column=1,
        sticky="ew",
        padx=8,
        pady=(8, 0)
    )
    ttk.Button(
        files,
        text="Salvar em",
        command=view.choose_output
    ).grid(row=1, column=2, pady=(8, 0))

    settings = ttk.LabelFrame(main, text="Parametros", padding=10)
    settings.grid(row=1, column=0, sticky="ew", pady=(10, 0))

    view.auto_detect_check = ttk.Checkbutton(
        settings,
        text="Deteccao automatica",
        variable=view.auto_detect_var
    )
    view.auto_detect_check.grid(row=0, column=0, sticky="w")

    view.auto_tracking_check = ttk.Checkbutton(
        settings,
        text="Tracking auto",
        variable=view.auto_tracking_var
    )
    view.auto_tracking_check.grid(row=1, column=0, sticky="w")

    add_spinbox(
        settings,
        "Amostras",
        view.sample_count_var,
        0,
        1,
        1,
        300
    )
    add_spinbox(
        settings,
        "Deteccao",
        view.detect_side_var,
        0,
        3,
        64,
        1600
    )
    add_spinbox(
        settings,
        "Detect every",
        view.detect_every_var,
        0,
        5,
        1,
        60
    )
    add_spinbox(
        settings,
        "Hold auto",
        view.auto_hold_var,
        1,
        1,
        0,
        240
    )
    add_spinbox(
        settings,
        "Hold pessoa",
        view.person_hold_var,
        1,
        3,
        0,
        600
    )

    ttk.Label(settings, text="Tracker pessoa").grid(
        row=1,
        column=5,
        sticky="w",
        padx=(16, 4)
    )
    ttk.Combobox(
        settings,
        textvariable=view.person_tracker_var,
        values=("csrt", "kcf", "mosse"),
        width=8,
        state="readonly"
    ).grid(row=1, column=6, sticky="w")

    ttk.Label(settings, text="Confianca").grid(
        row=2,
        column=0,
        sticky="w",
        pady=(10, 0)
    )
    ttk.Spinbox(
        settings,
        from_=0.05,
        to=0.95,
        increment=0.05,
        textvariable=view.confidence_var,
        width=8
    ).grid(row=2, column=1, sticky="w", pady=(10, 0))

    ttk.Label(settings, text="Frame manual").grid(
        row=2,
        column=2,
        sticky="w",
        pady=(10, 0)
    )
    ttk.Spinbox(
        settings,
        from_=0,
        to=999999,
        textvariable=view.manual_frame_var,
        width=10
    ).grid(row=2, column=3, sticky="w", pady=(10, 0))

    actions = ttk.Frame(settings)
    actions.grid(
        row=2,
        column=4,
        columnspan=3,
        sticky="w",
        padx=(16, 0),
        pady=(10, 0)
    )

    view.scan_button = ttk.Button(
        actions,
        text="Analisar video",
        command=view.start_scan
    )
    view.scan_button.grid(row=0, column=0)

    view.manual_button = ttk.Button(
        actions,
        text="Adicionar caixa manual",
        command=view.add_manual_candidate
    )
    view.manual_button.grid(row=0, column=1, padx=(8, 0))

    view.all_button = ttk.Button(
        actions,
        text="Marcar todos",
        command=view.select_all_candidates
    )
    view.all_button.grid(row=0, column=2, padx=(8, 0))

    view.clear_button = ttk.Button(
        actions,
        text="Limpar",
        command=view.clear_selection
    )
    view.clear_button.grid(row=0, column=3, padx=(8, 0))

    view.process_button = ttk.Button(
        actions,
        text="Processar",
        command=view.start_processing
    )
    view.process_button.grid(row=0, column=4, padx=(8, 0))

    ttk.Label(settings, text="Encoder").grid(
        row=3,
        column=0,
        sticky="w",
        pady=(10, 0)
    )
    ttk.Combobox(
        settings,
        textvariable=view.encoder_var,
        values=("libx264", "h264_amf", "h264_mf"),
        width=10,
        state="readonly"
    ).grid(row=3, column=1, sticky="w", pady=(10, 0))

    ttk.Label(settings, text="Preset").grid(
        row=3,
        column=2,
        sticky="w",
        pady=(10, 0)
    )
    ttk.Combobox(
        settings,
        textvariable=view.preset_var,
        values=(
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow"
        ),
        width=10,
        state="readonly"
    ).grid(row=3, column=3, sticky="w", pady=(10, 0))

    ttk.Label(settings, text="CRF").grid(
        row=3,
        column=4,
        sticky="w",
        pady=(10, 0)
    )
    ttk.Spinbox(
        settings,
        from_=0,
        to=51,
        textvariable=view.crf_var,
        width=8
    ).grid(row=3, column=5, sticky="w", pady=(10, 0))

    view.chunked_check = ttk.Checkbutton(
        settings,
        text="Particionar",
        variable=view.chunked_var
    )
    view.chunked_check.grid(row=4, column=0, sticky="w", pady=(10, 0))

    add_spinbox(
        settings,
        "Chunk s",
        view.chunk_seconds_var,
        4,
        1,
        1,
        3600
    )
    add_spinbox(
        settings,
        "Overlap s",
        view.overlap_seconds_var,
        4,
        3,
        0,
        60
    )
    add_spinbox(
        settings,
        "Workers",
        view.workers_var,
        4,
        5,
        1,
        16
    )
    add_spinbox(
        settings,
        "Threads CV",
        view.opencv_threads_var,
        5,
        1,
        0,
        32
    )

    view.selective_blur_check = ttk.Checkbutton(
        settings,
        text="Blur seletivo",
        variable=view.selective_blur_var
    )
    view.selective_blur_check.grid(row=5, column=0, sticky="w", pady=(10, 0))

    ttk.Label(settings, text="Similaridade").grid(
        row=5,
        column=3,
        sticky="w",
        padx=(16, 4),
        pady=(10, 0)
    )
    ttk.Spinbox(
        settings,
        from_=0.20,
        to=0.95,
        increment=0.05,
        textvariable=view.identity_threshold_var,
        width=8
    ).grid(row=5, column=4, sticky="w", pady=(10, 0))

    timeline = ttk.LabelFrame(
        main,
        text="Timeline e caixa manual por trecho",
        padding=8
    )
    timeline.grid(row=2, column=0, sticky="ew", pady=(10, 0))
    timeline.columnconfigure(1, weight=1)

    view.preview_canvas = tk.Canvas(
        timeline,
        width=PREVIEW_MAX_WIDTH,
        height=PREVIEW_MAX_HEIGHT,
        background="#111111",
        highlightthickness=0
    )
    view.preview_canvas.grid(
        row=0,
        column=0,
        rowspan=6,
        sticky="nw",
        padx=(0, 12)
    )
    view.preview_canvas.bind("<ButtonPress-1>", view.start_preview_drag)
    view.preview_canvas.bind("<B1-Motion>", view.move_preview_drag)
    view.preview_canvas.bind("<Button1-Motion>", view.move_preview_drag)
    view.preview_canvas.bind("<ButtonRelease-1>", view.end_preview_drag)

    ttk.Label(
        timeline,
        textvariable=view.timeline_label_var
    ).grid(row=0, column=1, columnspan=6, sticky="w")

    view.timeline_scale = ttk.Scale(
        timeline,
        from_=0,
        to=0,
        variable=view.timeline_var,
        command=view.on_timeline_move
    )
    view.timeline_scale.grid(
        row=1,
        column=1,
        columnspan=6,
        sticky="ew",
        pady=(4, 8)
    )

    ttk.Label(timeline, text="Ir para").grid(
        row=2,
        column=1,
        sticky="w"
    )
    view.seek_minute_spinbox = ttk.Spinbox(
        timeline,
        from_=0,
        to=999,
        increment=1,
        textvariable=view.seek_minute_var,
        width=6,
        command=view.seek_exact_time
    )
    view.seek_minute_spinbox.grid(
        row=2,
        column=2,
        sticky="w",
        padx=(4, 2)
    )
    ttk.Label(timeline, text="min").grid(
        row=2,
        column=3,
        sticky="w"
    )
    view.seek_second_spinbox = ttk.Spinbox(
        timeline,
        from_=0,
        to=59.99,
        increment=0.01,
        textvariable=view.seek_second_var,
        width=8,
        command=view.seek_exact_time
    )
    view.seek_second_spinbox.grid(
        row=2,
        column=4,
        sticky="w",
        padx=(8, 2)
    )
    ttk.Label(timeline, text="s").grid(
        row=2,
        column=5,
        sticky="w"
    )
    view.seek_button = ttk.Button(
        timeline,
        text="Ir",
        command=view.seek_exact_time
    )
    view.seek_button.grid(
        row=2,
        column=6,
        sticky="w",
        padx=(8, 0)
    )
    view.seek_minute_spinbox.bind(
        "<Return>",
        view.seek_exact_time
    )
    view.seek_second_spinbox.bind(
        "<Return>",
        view.seek_exact_time
    )

    ttk.Label(timeline, text="Inicio (s)").grid(
        row=3,
        column=1,
        sticky="w"
    )
    ttk.Entry(
        timeline,
        textvariable=view.start_second_var,
        width=10
    ).grid(row=3, column=2, sticky="w", padx=(4, 12))

    ttk.Label(timeline, text="Fim (s)").grid(
        row=3,
        column=3,
        sticky="w"
    )
    ttk.Entry(
        timeline,
        textvariable=view.end_second_var,
        width=10
    ).grid(row=3, column=4, sticky="w", padx=(4, 0))

    view.mark_start_button = ttk.Button(
        timeline,
        text="Inicio = tempo",
        command=view.set_segment_start
    )
    view.mark_start_button.grid(
        row=4,
        column=1,
        sticky="w",
        pady=(8, 0)
    )

    view.mark_end_button = ttk.Button(
        timeline,
        text="Fim = tempo",
        command=view.set_segment_end
    )
    view.mark_end_button.grid(
        row=4,
        column=2,
        sticky="w",
        pady=(8, 0),
        padx=(4, 0)
    )

    view.add_segment_button = ttk.Button(
        timeline,
        text="Adicionar trecho",
        command=view.add_segment_candidate
    )
    view.add_segment_button.grid(
        row=4,
        column=3,
        sticky="w",
        pady=(8, 0),
        padx=(12, 0)
    )

    view.clear_box_button = ttk.Button(
        timeline,
        text="Limpar caixa",
        command=view.clear_preview_box
    )
    view.clear_box_button.grid(
        row=4,
        column=4,
        sticky="w",
        pady=(8, 0),
        padx=(4, 0)
    )

    view.segment_canvas = tk.Canvas(
        timeline,
        height=22,
        background="#222222",
        highlightthickness=0
    )
    view.segment_canvas.grid(
        row=5,
        column=1,
        columnspan=6,
        sticky="ew",
        pady=(8, 0)
    )
    view.segment_canvas.bind(
        "<Configure>",
        lambda _event: view.render_segment_timeline()
    )
    view.segment_canvas.bind(
        "<Button-1>",
        view.seek_segment_timeline
    )

    faces = ttk.LabelFrame(main, text="Pessoas e trechos", padding=8)
    faces.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
    faces.columnconfigure(0, weight=1)
    faces.rowconfigure(0, weight=1)

    view.canvas = tk.Canvas(faces, highlightthickness=0)
    scrollbar = ttk.Scrollbar(
        faces,
        orient="vertical",
        command=view.canvas.yview
    )
    view.candidate_frame = ttk.Frame(view.canvas)
    view.candidate_window = view.canvas.create_window(
        (0, 0),
        window=view.candidate_frame,
        anchor="nw"
    )

    view.canvas.configure(yscrollcommand=scrollbar.set)
    view.canvas.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")

    view.candidate_frame.bind(
        "<Configure>",
        view.update_scrollregion
    )
    view.canvas.bind(
        "<Configure>",
        view.update_canvas_width
    )

    footer = ttk.Frame(main)
    footer.grid(row=4, column=0, sticky="ew", pady=(10, 0))
    footer.columnconfigure(0, weight=1)

    ttk.Label(
        footer,
        textvariable=view.status_var
    ).grid(row=0, column=0, sticky="w")

    view.cancel_button = ttk.Button(
        footer,
        text="Interromper",
        command=view.cancel_processing,
        state="disabled"
    )
    view.cancel_button.grid(row=0, column=1, sticky="e", padx=(8, 0))

    ttk.Progressbar(
        footer,
        variable=view.progress_var,
        maximum=100
    ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    view.render_candidates()
