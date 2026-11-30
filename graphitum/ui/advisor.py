"""Stats Advisor: three plain questions, one recommended test, and a button to run it."""
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QPushButton,
                               QSpinBox)

from ..analysis import recipes


class AdvisorDialog(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Stats Advisor")
        self.resize(560, 360)
        f = QFormLayout(self)
        self.goal = QComboBox()
        self.goal.addItems(recipes.GOALS)
        self.groups = QSpinBox()
        self.groups.setRange(1, 20)
        self.groups.setValue(2)
        self.paired = QCheckBox("The same samples or subjects are measured in every group (before/after, repeated)")
        self.normal = QCheckBox("Each group looks roughly bell-shaped (not sure? leave ticked, then check with "
                                "Statistics > Normality Test)")
        self.normal.setChecked(True)
        self.answer = QLabel()
        self.answer.setWordWrap(True)
        self.run = QPushButton("Run this test on the selected columns")
        f.addRow("What do you want to find out?", self.goal)
        f.addRow("How many groups (columns)?", self.groups)
        f.addRow(self.paired)
        f.addRow(self.normal)
        f.addRow(self.answer)
        f.addRow(self.run)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        for w in (self.goal, self.groups):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(self.update)
        for w in (self.paired, self.normal):
            w.toggled.connect(self.update)
        self.run.clicked.connect(self._run)
        self.update()

    def recommendation(self):
        return recipes.advise(self.goal.currentText(), self.groups.value(), self.paired.isChecked(),
                              self.normal.isChecked())

    def update(self, *a):
        compare = self.goal.currentText() == "Compare groups"
        self.groups.setEnabled(compare)
        self.paired.setEnabled(compare)
        name, path, why = self.recommendation()
        self.answer.setText(f"<h3>{name}</h3><p>{why}</p><p><i>Menu:</i> {path}</p>"
                            "<p>Select the columns in your workbook first (click their headers).</p>")

    def _run(self):
        name, path, _ = self.recommendation()
        actions = {"Welch two-sample t-test": "stats_t2", "Paired t-test": "stats_paired",
                   "One-way ANOVA with Tukey post-hoc": "stats_anova", "Pearson correlation": "stats_corr",
                   "Spearman correlation": "stats_corr", "Shapiro-Wilk test + Q-Q plot": "stats_normality",
                   "Bland-Altman plot": "plot_bland_altman", "PCA, then clustering": "stats_pca",
                   "One-sample t-test": "stats_t1"}
        m = self.main
        if name in actions:
            m.guard(getattr(m, actions[name]))
        else:  # nonparametric and repeated-measures tests are run from their menu entries
            label = path.split(" > ")[-1]
            act = next((a for t, a in m.acts.items() if t.startswith(label)), None)
            if act is None:
                m.statusBar().showMessage(f"Use {path}", 6000)
                return
            act.trigger()
        self.accept()
