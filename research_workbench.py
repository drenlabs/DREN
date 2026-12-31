# SPDX-License-Identifier: GPL-3.0-only
"""Connect research assistance views to the active DREN workbench."""
from PySide6.QtCore import Qt


class ResearchWorkbench:
    def __init__(self, window):
        self.window = window
        self.training = window.workshop.training
        self.experiments = window.workshop.experiments
        self.windows = {}
        self.model_contexts = {}
        self.active_models = set()
        self.training.doctor_requested.connect(self.show_doctor)
        self.training.explainer_requested.connect(self.show_explainer)
        self.training.recipe_builder_requested.connect(self.show_recipe)
        self.experiments.planner_requested.connect(self.show_planner)
        self.experiments.report_requested.connect(self.show_report)

    def _open(self, key, create):
        dialog = self.windows.get(key)
        if dialog is None:
            dialog = create()
            self.windows[key] = dialog
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.finished.connect(lambda _: self.windows.pop(key, None))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def model_context(self, owner):
        if (self.training.trainer.busy or self.experiments.gpu_busy or self.window.local_swarm_active
                or self.active_models.difference({owner})):
            return self.window.endpoint, []
        names = []
        for tag in self.window.remote_models:
            if not isinstance(tag, dict) or not isinstance(tag.get("name"), str):
                continue
            name = tag.get("name", "")
            key = self.window.cache_key(tag)
            records = (tag, self.window.cache.get(key, {}), self.window.swarm_checks.get(key, {}))
            if not name or name.endswith((":cloud", "-cloud")) or any(
                    item.get("remote_model") or item.get("remote_host") for item in records):
                continue
            if any(item.get("capabilities") and "completion" not in item["capabilities"] for item in records):
                continue
            names.append(name)
        return self.window.endpoint, names

    def refresh_models(self):
        for owner in ("doctor", "recipe"):
            dialog = self.windows.get(owner)
            if dialog is not None:
                context = self.model_context(owner)
                if self.model_contexts.get(owner) != context:
                    self.model_contexts[owner] = context
                    dialog.set_model_context(*context)

    def _model_busy(self, owner, active):
        if active:
            self.active_models.add(owner)
        else:
            self.active_models.discard(owner)
        self.window.sync_gpu_controls()

    def show_doctor(self):
        from diagnostics_view import DatasetDoctorDialog
        def create():
            context = self.model_context("doctor")
            self.model_contexts["doctor"] = context
            dialog = DatasetDoctorDialog(dataset_path=self.training.dataset.text(), parent=self.window,
                                         endpoint=context[0], models=context[1],
                                         model_context=lambda: self.model_context("doctor"))
            dialog.model_busy.connect(lambda busy: self._model_busy("doctor", busy))
            return dialog
        return self._open("doctor", create)

    def show_explainer(self):
        from diagnostics_view import TrainingFailureDialog
        def create():
            log = "\n".join(filter(None, (self.training.events.toPlainText(), self.training.status.text())))
            return TrainingFailureDialog(log_text=log, parent=self.window)
        return self._open("explainer", create)

    def show_planner(self):
        from research_assist_view import ResearchPlannerDialog
        def create():
            dialog = ResearchPlannerDialog(parent=self.window)
            dialog.open_workspace.connect(self.open_plan_step)
            return dialog
        return self._open("planner", create)

    def open_plan_step(self, destination):
        if destination == "recipe":
            self.show_recipe()
        elif destination == "report":
            self.show_report()
        elif destination in ("comparison", "dataset"):
            planner = self.windows["planner"]
            if self.window.selected_tag().get("backend") != "local":
                planner.status.setText("Select a local training checkpoint in DREN to open this experiment workspace. Your plan is available here.")
                return
            self.window.content_stack.setCurrentIndex(1)
            self.window.tabs.setCurrentWidget(self.window.workshop)
            self.window.workshop.pages.setCurrentWidget(self.experiments)
            page = self.experiments.comparison_container if destination == "comparison" else self.experiments.builder
            self.experiments.tabs.setCurrentWidget(page)
            # A modeless planner otherwise stays above the workspace it just opened.
            self.window.sync_navigation()
            planner.status.clear()
            planner.hide()

    def show_recipe(self):
        from research_assist_view import RecipeBuilderDialog
        def create():
            self.model_contexts["recipe"] = self.model_context("recipe")
            dialog = RecipeBuilderDialog(self.window.lab_controller.context, parent=self.window,
                                         model_context=lambda: self.model_context("recipe"))
            dialog.model_busy.connect(lambda busy: self._model_busy("recipe", busy))
            dialog.apply_requested.connect(self.apply_recipe)
            return dialog
        return self._open("recipe", create)

    def apply_recipe(self, plan):
        if (self.training.busy or self.training.queue_owned or self.experiments.queue.busy
                or self.training.resume_path.text().strip() or plan.get("resume_checkpoint")):
            self.windows["recipe"].status.setText("Finish the active job or leave checkpoint-resume mode before applying a draft.")
            return
        # Keep the exact checkpoint used for preflight when several are installed.
        self.window.content_stack.setCurrentIndex(1 if self.window.selected_name else 0)
        self.window.tabs.setCurrentWidget(self.window.workshop)
        self.window.workshop.pages.setCurrentWidget(self.training)
        self.window.sync_navigation()
        self.training.load_recipe(plan)
        self.windows["recipe"].accept()

    def show_report(self):
        from research_assist_view import ExperimentReportDialog
        def create():
            comparison = self.experiments.comparison
            record = self.training.runs.current() or self.training.last_result or None
            return ExperimentReportDialog(run=record, comparison=comparison.document() if comparison.records else None,
                                          parent=self.window)
        return self._open("report", create)

    def close(self):
        for dialog in tuple(self.windows.values()):
            dialog.close()
